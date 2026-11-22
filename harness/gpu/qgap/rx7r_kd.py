#!/usr/bin/env python3
"""rx7r_kd.py <cfg.json>: upstream's rx7r.py (QAT phase) with slot 26's knowledge distillation.

cfg key "kd" (part of the cfg, hence of the run's record; rx7r ignores unknown keys):
    {"teacher": "<bf16-phase model.tch>", "alpha": 0.5, "tau": 1.0, "teacher_phase": "bf16"}
In TRAINING mode only, the student's per-position loss becomes
    (1 - alpha) * CE(hard label) + alpha * tau^2 * CE(softmax(t/tau) || log_softmax(s/tau))
where t are the teacher's logits on the same micro-batch (same tokens, priors, document boundaries; no gradient).
The value returned to rx7r is still the hard-label CE sum (mix + (ce - mix).detach()), so train/loss in log.jsonl,
the watcher and every in-run evaluation stay comparable with plain-CE arms; only the gradient changes.
Eval mode (probe_loss, full_eval, the strict evaluation) is plain CE.

The teacher is built lazily on the first training forward on each rank: rx3.build_model(cfg, teacher_phase) +
arch.install (module globals of arch restored afterwards, as rx7r.carry_optimizer_state does) + rx3.load_init (strict).
Run from $HP_T3/tree through trun.sh exactly like rx7r.py:  trun.sh <n> <abs path>/rx7r_kd.py <cfg.json>
"""
import json
import os
import runpy
import sys

TREE = os.getcwd()
sys.path.insert(0, TREE)
import torch  # noqa: E402
import rx3  # noqa: E402  (puts the trainer tree on sys.path)
import arch  # noqa: E402
from pysrc.model import Transformer  # noqa: E402

_CFG = json.load(open(sys.argv[1]))
KD = dict(_CFG.get("kd") or {})
assert KD.get("teacher") and os.path.isfile(KD["teacher"]), "rx7r_kd.py: cfg.kd.teacher missing"
ALPHA = float(KD.get("alpha", 0.5))
TAU = float(KD.get("tau", 1.0))
_STATE = {"teacher": None, "calls": 0}


def build_teacher(device):
    saved = (arch.IMPL, arch.TRACE_FUSED, arch.HUB)
    tcfg = dict(_CFG)
    t, cfg = rx3.build_model(tcfg, KD.get("teacher_phase", "bf16"), device, False)
    arch.install(t, cfg, tcfg.get("arch"), False)
    arch.IMPL, arch.TRACE_FUSED, arch.HUB = saved
    rx3.load_init(t, KD["teacher"], True, device, int(os.environ.get("LOCAL_RANK", "0")) == 0)
    t.eval()
    for p in t.parameters():
        p.requires_grad_(False)
    return t


def kd_terms(logits, tlogits, output_tokens):
    """per-position hard CE and soft CE (nats), float32"""
    s = logits.reshape(-1, logits.size(-1)).float()
    t = tlogits.reshape(-1, tlogits.size(-1)).float()
    ce = torch.nn.functional.cross_entropy(s, output_tokens.flatten(), reduction="none")
    soft = -(torch.softmax(t / TAU, -1) * torch.log_softmax(s / TAU, -1)).sum(-1) * (TAU * TAU)
    return ce, soft


def forward_kd(self, input_tokens, priors, loss_mask, output_tokens, cumulative_sequence_lengths,
               override_window_size=None, initialize_scales=None):
    from pysrc.model import InitializeScales
    if initialize_scales is None:
        initialize_scales = InitializeScales(None, None)
    act = self.compute_last_activation(input_tokens=input_tokens, priors=priors,
                                       cumulative_sequence_lengths=cumulative_sequence_lengths,
                                       override_window_size=override_window_size, initialize_scales=initialize_scales)
    logits = self.last_activation_to_logits(act, priors=priors, initialize_scales=initialize_scales)
    m = loss_mask.flatten()
    if (not self.training or ALPHA == 0.0 or initialize_scales.weight_steps is not None
            or initialize_scales.activation_steps is not None):
        ce = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), output_tokens.flatten(),
                                               reduction="none")
        return torch.where(m, ce.to(torch.float32), 0.0).sum()
    if _STATE["teacher"] is None:
        _STATE["teacher"] = build_teacher(logits.device)
    tm = _STATE["teacher"]
    with torch.no_grad():
        none = InitializeScales(None, None)
        ta = tm.compute_last_activation(input_tokens=input_tokens, priors=priors,
                                        cumulative_sequence_lengths=cumulative_sequence_lengths,
                                        override_window_size=override_window_size, initialize_scales=none)
        tl = tm.last_activation_to_logits(ta, priors=priors, initialize_scales=none)
    ce, soft = kd_terms(logits, tl, output_tokens)
    ce_sum = torch.where(m, ce, 0.0).sum()
    mix_sum = torch.where(m, (1.0 - ALPHA) * ce + ALPHA * soft, 0.0).sum()
    _STATE["calls"] += 1
    if _STATE["calls"] <= 2 and int(os.environ.get("LOCAL_RANK", "0")) == 0:
        n = m.sum().clamp_min(1)
        tce = torch.where(m, torch.nn.functional.cross_entropy(tl.reshape(-1, tl.size(-1)).float(),
                                                               output_tokens.flatten(), reduction="none"), 0.0).sum()
        print("KD26 alpha %.3f tau %.2f: student CE %.5f soft %.5f teacher CE %.5f nats/pos (n=%d)"
              % (ALPHA, TAU, (ce_sum / n).item(), (torch.where(m, soft, 0.0).sum() / n).item(), (tce / n).item(),
                 int(n)), flush=True)
    return mix_sum + (ce_sum - mix_sum).detach()


Transformer.forward = forward_kd

if __name__ == "__main__":
    sys.argv = [os.path.join(TREE, "rx7r.py")] + sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
