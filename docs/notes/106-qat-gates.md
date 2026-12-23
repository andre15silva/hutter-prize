# Slot 106: cheap gates for January's QAT programme (J077, J029, J027, J038)

_2026-12-23. Branch `exp/106-qat-gates`, code `harness/slot106/`, evidence `$HP_WORK/runs/106-gates/`. Ideas from idea
swarm 2 (docs/notes/100-idea-swarm-2/README.md §2 item 6). Kill lines pre-registered in
board/slots/106-qat-gates.md (commit d66506d) before any job. Compute: 0.54 GPU-h (jobs 18826810, 18826948) +
5.1 CPU core-h (jobs 18826746, 18826781, 18826879, 18826944, 18827064) ≈ 0.86 GPU-h eq, cap 1.5 GPU-h + 8 core-h._

Score conversion used throughout: ΔS = s·ΔCE·487,298,491/8, s = 0.734 (b80w_fin's L1 slope), so 0.001 bits/token ≈
44.7 KB; at s 0.5 it is 30.5 KB.

## Verdicts

| gate | measured | kill line | verdict |
|---|---|---|---|
| J077 prior activation scale | init 0.000813 → 0.00274 after 1 QAT epoch, 0.00248 at e20, 0.00244 in b80w_fin (shipped 0.0022736, p2l2x20 0.00243): **×3.0 from init** | killed if the trained scale sits > ×1.5 from init | **KILLED** (p → 0.05). Also: min-scale at the prior site −0.00004 ± 0.0002, prior input in float **+0.0014** |
| J029 QAT length at wd 0 | matched-byte rate e12–e20: b80w −0.00221/epoch, p2l2x20 −0.00252/epoch: **ratio 0.88** | killed unless ≥ 1.5 | **KILLED**. The wd-0 lead halves over the cosine tail |
| J027 step 1 norms | median ‖W_wd0‖/‖W_ctl‖ at e16: **k10 1.298, k20 1.149** | live > 1.3, dead ≤ 1.1 | **unclear** → step 2 |
| J027 step 2 cooldowns | gap after equal 2-epoch cooldowns: k10 −0.00635 → −0.00304 (52 %), k20 −0.00236 → −0.00152 (35 %); **pooled shrink 47.6 %** | killed if > 60 % | **survives the line**, but about half the ladder gain is cooling |
| J038 activation rounding | zero-shot per-row min-scale on b80w_fin: **−0.00123 ± 0.00019** and **−0.00116 ± 0.00018** (two disjoint slices); slot 99 model **−0.00105 ± 0.00017**; null arms ±0.00025 | killed if < 0.0003; QAT arm funded if ≥ 0.0005 | **PASS, by 2–4×.** And the zero-shot gain itself needs no training |

## J077: the PPMd-prior activation scale was optimised

* Recipe (`pysrc/export_weights.py`, `make_reference_config`): activation `Quantization(buckets=256, scale_init="scaled_mean")`,
  so qmax 127 and k = 2/√127 = 0.1775. The init (`Quantize.initialize_scale`) is k·mean|x| averaged over `scale_steps`
  batches (64 in b80w). For the prior input (linear probabilities over the vocabulary) mean|p| ≈ 1/V, which gives about 0.00085.
* Read from the states (`norms106.py` → `norms106.json`): b80w step-0 QAT state `init_q0_model.tch` **0.000813**; e1
  0.002741, e2 0.002641, e4 0.002651, e8 0.002417, e12 0.002322, e16 0.002547, e20 0.002484; b80w_fin 0.002445;
  p2l2x20 q0 0.000813 → e20 0.002430; shipped 2.0 container 0.0022736.
* The LSQ gradient (with its 1/√(numel·qmax) scaling) moved the scale ×3.4 within the first epoch. Three independent QATs then
  settle at 0.0023–0.0025, so the clip at p ≈ 0.31 is QAT's choice. At the other 147 sites the scales move too (median e20/q0
  0.20; 95 % of sites move by more than ×1.5).
* The J038 job adds two zero-shot numbers on b80w_fin. Finer rounding at the prior site is worth nothing
  (min-scale prior only: −0.000035 ± 0.000206). The co-adapted clip is load-bearing: the prior input in float costs
  **+0.00143 ± 0.00022**.
* Closed. Upstream's `prior_embedding_on_logprobs` path would need a QAT resume to buy back a clip that the network
  uses, and there is no measured loss to recover.

## J029: no case for longer QAT at weight decay 0

`rate106.py` → `rate106.json`. Same seed, data order and 20-epoch cosine for b80w (Muon wd 0) and p2l2x20 (wd 0.1). The
per-epoch mean train bits/token is CE_e, the C1 proxy is C_e (`rate/weight_symbol_entropy_proxy_B`), and M = CE + λ·C with
λ = 4.47e-8 bits/token per byte.

| run | d = slope of M, e12–e20 | e14–e20 | e16–e20 | CE-only e12–e20 |
|---|---:|---:|---:|---:|
| b80w (wd 0) | −0.002213 | −0.001941 | −0.001595 | −0.001863 |
| p2l2x20 (wd 0.1) | −0.002521 | −0.002272 | −0.001945 | −0.002122 |
| ratio b80w/p2l2x20 | **0.88** | 0.85 | 0.82 | 0.88 |
| l2x40 (wd 0.1, 40 ep) e32–e40 | −0.000924 | | | −0.000846 |
| m46wd0 / m46ctl (5 ep) e2–e5 | −0.01499 / −0.01508 | | | |

* The paired gap b80w − p2l2x20 in M (same batches) is −0.0003 at e1, −0.0048 at e9 (its largest), −0.0046 at e12,
  −0.0038 at e16 and **−0.0024 at e20**. The final strict gap is −0.00254 (slot 80).
* So in QAT the wd-0 lead is built at high LR and then halves while the LR anneals. Late in the run wd 0 improves *more slowly*
  than wd 0.1, not 1.5× faster. More epochs at wd 0 have no measured tailwind, and a lower-peak resume has nothing to keep.
* Closed: no length arm and no separate peak-LR arm on J029's account. I15 may still run its own Muon-control arm, with no
  J029 credit.
* The same picture (a lead earned at high LR and given back under annealing) is J027's confound, seen here at full scale inside QAT.

## J027: about half the ladder's wd-0 gain is cooling

**Step 1** (`norms106.py`): per-tensor Frobenius norms of the 192 Muon matrices (blocks.*, 2-D) at e16, step 7102 (k10) /
3537 (k20), wd0 (`runs/44-ladder/kN/wd0`) vs ctl (`runs/33-ladder/kN/ftlr0.0005/ctl`), same parent:

| rung | median ratio | q10–q90 | share > 1.3 | global (√Σ‖W‖²) | wd0 / parent | ctl / parent |
|---|---:|---|---:|---:|---:|---:|
| k10 | 1.298 | 1.13–1.35 | 48 % | 1.273 | 1.11 | 0.86 |
| k20 | 1.149 | 1.08–1.17 | 0 % | 1.141 | 1.05 | 0.91 |

The AdamW 2-D tensors (embeddings, prior embedding, unembedding) are unchanged (0.99–1.02). Muon's update has a fixed RMS,
so the angular step per update scales as lr/‖W‖. At e16 the wd-0 trunk therefore runs at about 0.77× (k10) / 0.87× (k20)
of the control's effective LR. Step 1 is unclear by the pre-registered rule, so step 2 ran.

**Step 2** (`cool106_cfg.py`, `cool106.sbatch`; jobs 18826810 (k20; its k10 arms ran out of memory with 4 arms on a 40 GB
A100) and 18826948 (k10)). Both e16 states (model plus Muon/AdamW moments) were cooled with a cosine from the e16 LR multiplier
(0.855) to 0 over 2 epochs. The data order is the same for both arms, and each arm keeps its own Muon wd. The eval is the
rung's full package, as in slot 44.

| rung | e16 wd0 / ctl | gap e16 | gap after 1 cool epoch | cooled wd0 / ctl | gap cooled | shrink |
|---|---|---:|---:|---|---:|---:|
| k10 | 1.712994 / 1.719344 | −0.006350 | −0.004683 | 1.704066 / 1.707101 | −0.003035 | 52.2 % |
| k20 | 1.809467 / 1.811823 | −0.002357 | −0.001901 | 1.803888 / 1.805411 | −0.001523 | 35.4 % |
| pooled | | −0.008706 | | | −0.004558 | **47.6 %** |

* Measured against the pre-registered kill line (> 60 %), J027 **survives**. The confound is real, though: about half the
  ladder gap disappears under an equal cooldown.
* The shrink is largest at k10, the rung whose decay memory (τ 45 epochs) is closest to full scale (37). The gap was
  still shrinking between cooldown epochs 1 and 2.
* J029's full-scale QAT pair shows the same give-back (−0.0048 → −0.0024).
* Re-pricing the swarm's arithmetic: the full-scale bf16 increment of 0.004–0.008 becomes about 0.002–0.004 after cooling. At
  QAT retention 0.2–0.5 that is 0.0004–0.0020 bits/token, or 18–89 KB. The central is about **20–25 KB** (swarm: 37 KB), for
  about 46 GPU-h of training plus about 15 GPU-h of verification. That is far from the −60 KB bar.

## J038: the activation rounding is worth ≈ 0.0012 bits/token, zero-shot

`eval106.py` / `eval106.sbatch`. The model is built on CPU with slot 31's reference kernels (`cpu31.build`, strict fp32-phase
model, int4 weights round-to-nearest with b80w's `mixed_q7.npz`), as in slot 98. Scoring is paired over held-out
documents (slot 31's sample, documents ≤ 16,384 rows, seed-31 permutation). The SE is a ratio estimator over batches of
≤ 4,096 rows.

The **min-scale** arm replaces the scale of every one of the 160 int8 activation quantisers (all `Quantize(batched=True)`:
matvec inputs, softmax q/k/v per head, prior/embedding/unembedding inputs) per row and block with
s_t = min(s_static, max|x_t|/127). Wherever today's quantiser clips, the result is identical. Rows whose range is below the
static range get finer steps, and their small values stop rounding to 0.

| model, slice | scored tokens | base bits/token | min-scale Δ | other arms |
|---|---:|---:|---:|---|
| b80w_fin, shards 10–13 (job 18826781) | 217,647 | 1.435712 | **−0.001234 ± 0.000190** | all act. quantisers off +0.001718 ± 0.000313; prior min −0.000035; prior off +0.001428 |
| b80w_fin, shards 14–17 (job 18826879) | 271,594 | 1.459509 | **−0.001164 ± 0.000177** | repeat of static: exactly 0 (deterministic); per-site below |
| b80w_frz2_fin = slot 99 model, shards 10–13 (job 18826944) | 217,647 | 1.434865 | **−0.001049 ± 0.000173** | only mlp.down + out-proj + softmax values: −0.000854 ± 0.000157 |
| b80w_fin, shards 10–13, null arms (job 18827064) | 187,550 | 1.452090 | min −0.001407 ± 0.000198; min at scale ×1.004 / ×0.996: −0.001211 / −0.001490 | scale ×1.004 / ×0.996 / ×1.008 / ×0.992: +0.00011 / −0.00020 / −0.00025 / −0.00024 (±0.0002) |

* Pooled over the two b80w_fin slices: **−0.00120 ± 0.00013** bits/token. The null arms (static scales moved by 0.4–0.8 %,
  which shuffles roundings with ~0 systematic effect) show the "rounding lottery" at about ±0.0002. Min-scale sits 5–7σ
  outside it.
* **Where it comes from** (shards 14–17, one family at a time): mlp.down input −0.00086 ± 0.00016 and attention
  output-projection input −0.00033 ± 0.00014. Every other family is within ±0.00025 of 0 (softmax q/k/v −0.00015, input
  embeddings/prior/unembedding −0.00025 ± 0.00020, q/k/v/gate projections ≈ 0).
* Those are the sites that see small rows. The share of rows with max|x| < 127·s/4 is mlp.down 21 % (5–66 % by layer),
  output projection 11 % (up to 52 %) and softmax values 15 %. Every RMS-normed input (q/k/v/up/gate projections) is at 0 %.
* Clipped entries are rare everywhere: 0.004–0.06 % per site, 0.3 % at the prior input and 0.4 % at the match projection.
  The learned clip acts on the extreme tail only.
* Reading. QAT co-adapted the weights to the clip (switching quantisers off costs +0.0017), but it cannot co-adapt to the
  coarse rounding of small rows. That part is plain noise, and a per-row scale removes most of it without touching the clip.
  The short list's premise that "the gap is all weights" holds only for the co-adapted part.

**S-equivalent (zero-shot, no training).** Slot 99 model, all sites: −0.00105 × 44.7 = **−47 KB at s 0.734** (−32 KB at
s 0.5). The three small-row families only: −38 KB / −26 KB. Caveats:
* It is a CPU slice (base 1.43–1.46 vs 1.409 strict on the full data).
* It is the PyTorch reference, not the compressor's engine.
* It needs an engine change, sketched below, whose run-time cost is unmeasured.

**Engine change (sketch).** In `cpp_infer/src/kernels.cpp:quantize_i8` and its callers, per input vector (per head block
for q/k/v):
* compute s_t = min(s_act, absmax/127);
* quantise with s_t;
* multiply the matvec outputs by s_t/s_act (the precomputed `fold` = s_act·s_w stays).

The cost is one absmax pass over the 192–1,024 inputs per matvec; it is cheaper still if limited to mlp.down + out-proj +
softmax values. The encoder and decoder compute the same s_t, so bit-exactness is unaffected and the container is
unchanged (0 B).

## Recommended January programme

Bar for any full-scale arm (pre-registered): **≤ −60 KB vs the slot 99 model** (b80w_frz2_fin), real container, strict CE.

1. **J038-A, engine per-row min-scale: zero GPU. Do it first; it can start before January.**
   * Work: implement in the compressor's engine; check bit-exact encode/decode on a prefix; measure the time cost; run an
     L1 slice on the real coder with the slot 99 container.
   * Bank it if L1 gives ≤ −25 KB and the time cost is ≤ 0.15 h. If time is tight, use only the three families
     (−0.00085 zero-shot).
   * Expected −35…−50 KB, p ≈ 0.7. It stacks with the rANS recode (−27.6 KB) and every CPU-side item, and needs no retraining.
2. **J038-B, the slot 99 finish redone with min-scale in the training forward: about 9 GPU-h.**
   * Run frz2 (2 A100, ≈ 2 GPU-h) + 07_fp32 e1 (4 A100, ≈ 5 GPU-h) + strict eval/export (≈ 1–2 GPU-h), with the same
     QuantizeFunction forward patched to min-scale. The LSQ scale gradient then flows only through rows that use s_static.
   * The weights can co-adapt to the finer rounding.
   * Pass if ΔS ≤ −60 KB vs slot 99 **and** it beats slot 99 + zero-shot min-scale by ≥ 0.0003 bits/token (≈ 13 KB).
     Otherwise bank A alone.
   * This is the swarm's "QAT resume vs matched static control" folded into the finish that has to be redone anyway.
3. **J027: do not fund the ~46 + 15 GPU-h full-scale trunk.**
   * It survives its kill line (47.6 % < 60 %), but the cooled central is about 20–25 KB against a −60 KB bar.
   * If money is left after 1–2 and I15, the next gate is the short list's ladder QAT pair (k10, wd0 vs ctl trunk
     *after equal cooldown*, slot 66's 12-epoch recipe, a second k10 seed; kill if post-QAT Δ > −0.0010 or the seeds disagree).
   * Its price should be checked against slot 66's records first.
   * Its answer also lowers J217's case: doublings at wd 0 are worth less than "decay explains the forgetting" suggested.
4. **J029: closed.** No length arm and no peak-LR arm. QAT at wd 0 gives back half its lead under annealing.
5. **J077: closed** (p 0.05). The prior clip is QAT's choice, and the prior site has no rounding loss.

Programme cost: about 9 GPU-h (B) plus CPU for A, against an expected −35…−50 KB (A) and −10…−30 KB more at p ≈ 0.3 (B).
That leaves most of January's ~70–100 GPU-h for I15 and any bundled re-QAT.
