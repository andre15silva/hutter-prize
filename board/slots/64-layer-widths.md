# Slot 64 (fresh explorer): per-layer MLP widths at fixed bytes and time (questions slot 28's width optimum)

**Claimed 2026-11-25** (second pick; the first collided with slot 63, see `64-parse-state-inputs.md`).

**Approach.** Slot 28 found today's width (d_mlp 1024) to be the S-optimum, but only for a *uniform* width: d_mlp is
one config value, so every one of the 16 MLPs has 1024 units (slot 05 note: "the width stays uniform across layers
because d_mlp is one config value"). The S-optimal *allocation* of the same total units across layers was never
measured. Slot 38's eval0 map shows whole-MLP damage ranging from 51x to 310x break-even across layers, which hints
that the marginal unit is worth very different amounts in different layers. Move units from layers where the
marginal unit is cheap to layers where it is valuable, keeping the total (hence bytes, and to first order run time)
fixed.

**Ceiling arithmetic.** Log-linear per layer (CE = const - sum_l b_l ln N_l, the least curved form, so an upper
bound for given b_l): the optimum is N_l proportional to b_l and the gain over uniform is B * KL(w || uniform),
w_l = b_l / B, B = total MLP-width slope (slot 28's prune arms: 0.14-0.20 bits/token per e-fold). If half the
layers have 2x the marginal value of the other half, KL = 0.057 nats, gain ~0.011 bits/token ~0.5 MB of S at
46.6 MB per bit/token; 1.5x gives ~0.19 MB. So >= 0.3 MB needs >= ~1.8x spread of post-retraining marginal value.
Bytes ~0 (per-unit cost differs slightly by layer), run time ~0 (same total MACs).

**What I deliberately do not assume.** That uniform width is near-optimal because the total is; that eval0 damage
ranks layers the same way after retraining (38: depth healed 11-25x, width ~11x); that the gain survives QAT
(slot 46's precision reallocation kept only 10-13 % after retraining).

**Falsifying experiment (kill line in board/log.md before running).** (1) Per-layer marginal value at eval0: prune
the 12.5 % least-salient units (Fisher) of one layer at a time, 16 evaluations on the k40 rung package (< 0.3 GPU-h),
plus slot 05's per-layer Fisher table. Upper bound = B * KL(w || uniform) with w from the per-layer marginal damage.
Kill if the bound < 0.3 MB with healing assumed uniform. (2) If alive: a ladder arm with the reallocated widths vs
the matched uniform control (<= 4 GPU-h), kill if the projected full-scale gain < 0.1 MB.

**Untried families on my list** (written before reading the main line; ceilings, and the check done):
1. Questions "weights paid twice": hrules "Relaxations" + hfaq rationale read: S = L(C)+L(D)+L(A) when C outputs D;
   the FAQ prices shipped tables 2-3x on purpose. Confirmed; 0 unless weights are derivable in comp9 (slot 12).
2. Questions "price of a CPU hour" (supply side, faster kernel): 487 M tokens / 26.5 h with ~9.3 M weights is
   ~25 GB/s of int4 weights per core (bandwidth-bound); int8 activations already shipped (slot 59's note). Also
   the 5 h headroom is machine-specific: neif 1.0 used 96 % of the limit at T = 1707 vs 90-93 % at T = 1284-1306.
   Dead on paper (and a risk note: headroom is thinner on fast desktops).
3. Questions "width optimum 0.9-1.0x": claimed here, as allocation rather than size.
4. Questions "0.77 / 0.51 pass-through": complement-weighted training (slot 09/47 territory). 0.05-0.3 MB.
5. Typed number stream: digits are 3.6 % of bits at 1.44 bits/digit (slot 27's dump) => <= 0.1 MB. Dead.
6. Hierarchical corpus coding (outline first): small given slot 14's link oracle <= 100 KB.
7. Encoder search over non-unique parses: slot 11 measured 3 KB of non-canonical mass. Dead.
8. Questions "3.0 bits/weight": relative-entropy (MIRACLE) weight coding; space-filling gap 0.254 b/w ~0.64 MB
   in theory, eaten by block overhead; slots 23/48 lost after retraining. Dead on paper.
9. Parse-state inputs (slot 63's).

**Status 2026-11-26: CLOSED (negative).** Screen A (eval0) passed: per-layer slope spread 3.7×, bound 0.43 MB. Test B
(full-scale non-uniform prune pg768, job 18481569) killed at e4: dCE +0.03796 vs p768's +0.03863 (0.983×; predicted
0.81×). Layer differences heal within ~2 epochs; implied reallocation gain ≈ 0.05–0.11 MB. GPU used ≈ 3.35 GPU-h.
Write-up: docs/notes/64-layer-widths.md.
