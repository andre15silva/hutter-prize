# Slot 64 (fresh explorer): zero-byte parse-state inputs to the transformer

**Approach.** Give the transformer, at every row, a few deterministic features of the *past* stream that a small
network must otherwise reconstruct with attention / KDA state: wiki-syntax nesting state (inside `[[ ]]`, `{{ }}`,
`<ref>`, table, how deep), table column index since the last row separator, section depth, and position inside the
current dictionary code / word. Each feature is a small embedding added at the input (zero-initialised, so the
parent is reproduced exactly at step 0). Weight cost ≈ 10–20 KB (×2), run time ≈ 0 (one add per row), computed
identically in comp9 and decomp9 from already decoded bytes. Direction 2 of the bar ("what the network sees").

**Ceiling arithmetic.** 0.5 % of 1.4051 bits/token = 0.007 bits/token ≈ 0.33 MB of S at 0.47 MB per 0.01
(pass-through 0.77 included); bytes −0.02 MB. Realistic range 0.05–0.3 MB; the claim is the 0.3 MB end.

**What I deliberately do not assume.** That a 10 M-parameter network already tracks long-range syntax state
"because it could"; that the late-fusion result of CPU context rows (≈ 0) bounds early fusion; that features
help uniformly (they may only help markup, which is a small share of bits).

**Falsifying experiment (kill line in board/log.md before running).** (a) CPU: bits the coder/transformer spends on
rows by parse state, and a linear probe of the parent's hidden state for each feature; (b) ≤ 2 GPU-h: short
fine-tune of the trained parent with zero-init feature embeddings vs an identical control fine-tune without them,
strict CE on a held slice. Kill if the gain is < 0.1 % CE (≈ 0.065 MB) at the rung.

**Untried families on my list** (private list in my scratch; ceilings):
1. Questions "weights paid twice": read hrules/hfaq — killed by reading (C outputs D ⇒ L(C)+L(D)+L(A); the FAQ
   prices shipped tables 2–3× on purpose). 0 unless weights are cheaply derivable from enwik9 inside comp9 (slot 12).
2. Questions "price of a CPU hour" (supply side): non-bit-exact integer inference kernel; arithmetic says the
   engine already streams ~25 GB/s of int4 weights per core (bandwidth-bound) ⇒ ≤ 0.1–0.2 MB. Check the kernel.
3. Questions "width optimum 0.9–1.0×": re-fit slot 28's curve with the time term removed ⇒ optimum ≈ 1.07, ≈ −50 KB;
   depth (38) and width (28) have equal marginal value per parameter ⇒ shape near optimal. Check 28's decomposition.
4. Questions "0.77 / 0.51 pass-through": complement-weighted training (close to 09/47). 0.05–0.3 MB.
5. Typed number stream (digits coded with a magnitude/date model). Digits' bit share × ~10 %.
6. Hierarchical corpus coding (global outline first). Small given slot 14's link oracle ≤ 100 KB.
7. Encoder search over non-unique parses with bits-back cost. ≤ 50 KB.
8. Questions "3.0 bits/weight": relative-entropy (MIRACLE) coding of a variational posterior; 0.254 b/w
   space-filling gap ≈ 0.64 MB ceiling, block overhead likely eats it.
