#!/usr/bin/env python3
"""rx7r_pqn.py <cfg.json> (slot 73): upstream's rx7r.py unchanged, with fakequant.install wrapped so that, during the
first part of QAT, a share (1 - p) of the rows of every per-row int4 weight quantizer is NOT hard-rounded in the
training forward. p ramps linearly from P0 at the start of QAT to 1 at fraction F1 of the updates; from F1 to the end
every row is hard-rounded (plain STE QAT = the control), so the endpoint is co-adapted to its real codes.

env PQN73_MODE:
  none  no wrapping at all (bit-identical code path to slot 68's arm68.sh control)
  qn    Quant-Noise (Fan et al. 2020): the soft rows pass in float (exact gradients)
  pqn   pseudo-quantisation noise (DiffQ / NIPQ): soft rows get w + AMP * s * u, u ~ U(-1/2, 1/2) per weight, clamped to
        the row's range [-q s, q s]; s is detached on the noise path (scales learn only from hard rows, LSQ-normalised)
env PQN73_P0 (default 0.5), PQN73_F1 (default 0.6), PQN73_AMP (default 1.0).
Row masks and noise are drawn from a generator seeded by (update fraction, tensor index), so a recomputed forward in
the same update sees the same draw. Eval / probe / bake (no grad) always use the hard quantizer.
Run from $HP_T3/tree through trun.sh like rx7r.py (copy of slot 48's rx7r_dq.py wrapper)."""
import os
import runpy
import sys
import types

TREE = os.path.join(os.environ["HP_T3"], "tree")
sys.path.insert(0, TREE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rx3  # noqa: E402,F401
import fakequant  # noqa: E402
import torch  # noqa: E402
import pysrc.optimizer as _O  # noqa: E402

MODE = os.environ.get("PQN73_MODE", "none")
P0 = float(os.environ.get("PQN73_P0", "0.5"))
F1 = float(os.environ.get("PQN73_F1", "0.6"))
AMP = float(os.environ.get("PQN73_AMP", "1.0"))
assert MODE in ("none", "qn", "pqn"), MODE
STATE = {"f": 0.0, "n_soft_calls": 0, "last_p_print": -1.0}


def p_hard(f):
    if f >= F1:
        return 1.0
    return P0 + (1.0 - P0) * f / F1


_orig_upd = _O.Optimizers.update_learning_rate_schedule


def _upd(self, fraction_done):
    STATE["f"] = float(fraction_done)
    return _orig_upd(self, fraction_done=fraction_done)


_orig_install = fakequant.install


def _install(raw_model, verbose=False):
    r = _orig_install(raw_model, verbose=verbose)
    if MODE == "none":
        return r
    _O.Optimizers.update_learning_rate_schedule = _upd
    from pysrc.quantization import Quantize
    n = 0
    for name, mod in raw_model.named_modules():
        if not isinstance(mod, Quantize) or mod.batched or not hasattr(mod, "qrow") or len(mod.size) != 2:
            continue
        orig = mod.forward

        def fwd(self, input, initialize_scales_steps, return_ints, _orig=orig, _i=n):
            if initialize_scales_steps is not None or return_ints or not torch.is_grad_enabled():
                return _orig(input, initialize_scales_steps, return_ints)
            f = STATE["f"]
            p = p_hard(f)
            if p >= 1.0:
                return _orig(input, initialize_scales_steps, return_ints)
            hard = _orig(input, None, False)
            g = torch.Generator(device=input.device)
            g.manual_seed((int(round(f * 1e9)) * 1000003 + _i * 7919) & 0x7FFFFFFFFFFFFFFF)
            rows = input.shape[0]
            m = torch.rand(rows, 1, generator=g, device=input.device) < p
            if MODE == "qn":
                soft = input
            else:
                s = self.scale.detach().view(-1, 1).to(torch.bfloat16).float()
                q = self.qrow.view(-1, 1).float()
                u = torch.rand(input.shape, generator=g, device=input.device) - 0.5
                x = input.float() + AMP * s * u
                soft = torch.maximum(torch.minimum(x, q * s), -q * s).to(input.dtype)
            STATE["n_soft_calls"] += 1
            if _i == 0 and f - STATE["last_p_print"] >= 0.05:
                STATE["last_p_print"] = f
                print("pqn73: f %.4f p_hard %.4f soft rows %d/%d (tensor 0)" % (f, p, int((~m).sum()), rows), flush=True)
            return torch.where(m, hard, soft)

        mod.forward = types.MethodType(fwd, mod)
        n += 1
    if verbose:
        print("pqn73: mode %s P0 %g F1 %g AMP %g on %d per-row weight quantizers" % (MODE, P0, F1, AMP, n), flush=True)
    return r


fakequant.install = _install
sys.argv = [os.path.join(TREE, "rx7r.py")] + sys.argv[1:]
runpy.run_path(os.path.join(TREE, "rx7r.py"), run_name="__main__")
