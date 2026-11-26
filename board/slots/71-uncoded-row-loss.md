# Slot 71 (fresh explorer): rows the coder never pays for, inside the training loss

**Family.** Question one design choice of the transformer's training: *the loss covers every row the network
reads*. Some rows are inserted context (link context and other inserted classes, ~2.5 h of the 26.5 h of
inference for link context alone, so roughly 10-20 % of rows) and are never coded. If the trainer puts
cross-entropy on them, a share of the network's fixed capacity (bytes are the binding resource, not hours) goes to
rows worth 0 B of S. Masking them (or, more generally, weighting each row by what the coder pays for it) moves that
capacity to coded rows.

**Ceiling (arithmetic).** If a share f ≈ 0.10-0.20 of the loss mass sits on uncoded rows, masking is roughly a
1/(1-f) ≈ 1.1-1.25× increase of the capacity spent on coded rows. Using the project's exchange rate
(0.01 bits/token = 0.47 MB), a 0.005-0.012 bits/token gain on coded rows would be 0.23-0.55 MB, with zero
extra bytes and zero extra run time. Plausible ceiling ≈ 0.3-0.5 MB; it is 0 if they are already masked.

**What I will deliberately not assume.** (1) That the main line's trainer already masks uncoded rows: I will read
it. (2) That predicting inserted rows is harmless "practice" for the coded rows (it may be, which is the main way
this dies). (3) That a gain in in-sample bits/token on coded rows passes to S at the usual 0.77 without a check.
(4) That the ladder's ln-N extrapolation holds for a loss-mask change (I will look at the trend over rungs).

**Falsifying experiment (cheap first).**
1. Read the trainer and the row builder (free). Kill line: uncoded rows already carry zero loss weight, or they
   are < 5 % of the loss mass -> dead (ceiling < 0.1 MB).
2. If alive: ladder fine-tune from the trained parent at one or two rungs, masked vs unmasked control (same
   steps, same seed), compare strict bits/token on coded rows only. Kill line (to be written in board/log.md before
   running): gain < 0.002 bits/token at the rung -> dead. Budget ≤ 5 GPU-h.

**Untried-families list (my own, written before reading the claims).**
* Non-weight bytes of the programs (~298 KB per copy, counted twice): what is inside the binary beyond what slot 11's
  flags/packer covered. Ceiling 0-0.3 MB; kill = inspect the binary (minutes).
* Dictionary growth for the transformer (opposite direction of slot 55). Taken meanwhile by slot 70.
* Retrained longer softmax reach (4096) bought with spare hours; questions slot 61's by-reading estimate. ≤ 0.3-0.47 MB
  minus attention time; 3-5 GPU-h.
* Shape at fixed bytes: depth/width ratio and the KDA:softmax layer mix. Paper check from slots 28/38 suggests the
  aspect ratio is near its optimum (< 0.1 MB); layer mix unknown (0.1-0.3 MB).
* Zero-byte online second neural model mixed in, run in freed hours (0.1-0.2 MB).
* The judge's time allowance on an AVX-heavy workload (validity, not gain). Taken meanwhile by slot 70.
* Encoder-side choice among equivalent parses with a deterministic decoder (≈ 0 on paper).

## 2026-11-25T21:05Z — first family killed by reading; second family claimed (this file keeps its name for the timestamp)
**Uncoded rows in the loss: dead by reading.** The trainer already gives every inserted row zero loss weight:
`zctx/zpaket.build_document` sets `src = -1` for everything inserted, and `zctx/zploader._make_micro_batch` scores a row
only when its target is a body token of the original stream (`bewerte = (ziel >= schwelle) & ~unterdrueckt`; the title
is masked too, it comes from the title list). `pysrc/model.py:1347` sums the loss under that mask. Ceiling 0.
Also dead by reading on my list: program bytes (slot 11: 395 KB in S, the entry's packer beats paq8px -12L, the code is
the CM itself), int8 activations (slot 04: free on the deployed model), longer retrained softmax reach (≤ 0.28 MB before
its hours: slot 61 and neif 1.0's trained 2048→2560 ≈ −33 KB).

## Second family (claimed): the size optimum measured on pruned parents vs on models trained from scratch
**Number questioned:** slot 28's size verdict ("today's width is the S-optimum; shrinking closed": p512 +0.0712 at e16,
p768 +0.039 at e4, against break-even +0.0496 / +0.0248). Every full-scale point is *prune mode*: a Fisher-pruned copy
of a ~700-epoch parent retrained 4–16 epochs, against the parent continuing. Slot 33's ladder found that mode
overstates a width cut: a from-scratch half-MLP model loses much less than a pruned one at the same rung (k40: cooled
from-scratch +0.0277 at E 80 vs prune +0.0468). Slot 66 then judged shrinking on prune-mode gaps ("the size verdict must
keep coming from full-scale gaps"). Nobody has measured whether a smaller model *trained from scratch to convergence*
keeps that advantage.

**What changes if it is wrong.** With ρ = (from-scratch gap at convergence) / (prune-mode gap): S(×0.5 MLP) − S(today)
≈ (ρ·0.0712 − 0.0496) × 46.6 MB, and ×0.75 ≈ (ρ·0.032 − 0.0248) × 46.6 MB. ρ ≤ 0.6 gives ≤ −0.3 MB (ρ = 0.4: −1.0 MB at
×0.5); ρ ≥ 0.75 gives nothing. No run time, no new code in the coder beyond the d_mlp engine changes slot 28 listed.

**What I deliberately do not assume.** That prune-mode gaps measure capacity (they include unhealed damage); that the
rung from-scratch advantage survives long training (smaller models converge sooner, so it may be an under-training
artefact); that the rungs' epoch axis maps to the full model's (tokens per parameter per epoch are matched, 0.0195 vs
0.0191, so I take E as comparable, and flag it).

**Falsifying experiment (≤ 0.5 GPU-h).** The existing k40 cooled pairs give ρ(E) = 0.24 / 0.43 / 0.59 at E = 20 / 40 / 80
(gaps +0.0113 / +0.0202 / +0.0277 vs prune +0.0468), rising. One more doubling: cool slot 33's p05 trunk milestone e0128
exactly as its ctl.c128 (32 epochs to 0.025×, lr 4e-3, same seed and data order) and compare with ctl.c128 (1.908414).
Kill line in board/log.md before submission.

## Status 2026-11-26T04:25Z — closed (KILLED)
k40 / k20 from-scratch half-MLP gap at E 160: +0.0317 / +0.0321 bits/token, ρ = 0.68 of the prune-mode gap on both rungs,
above the kill line (+0.0285) and still rising at k40 (ρ 0.24 → 0.43 → 0.59 → 0.68 over E 20 → 160). The from-scratch
advantage is under-training; slot 28's size verdict stands. GPU 0.78 GPU-h (job 18483106). Write-up docs/notes/71-scratch-size.md.
No family left above the bar on my list.
