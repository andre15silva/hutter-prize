# Slot 56 (fresh explorer): zero-byte state expansion of the transformer's recurrent mixers

**Family.** Use run time, not shipped bytes, to buy transformer quality: grow the *memory* of the recurrent
(KDA / linear-attention) token mixers without adding parameters. Candidates: parameter-free feature maps on keys and
queries (gated pairwise / polynomial features of the existing k and q, so the delta-rule state goes from d_k x d_v to
phi(d_k) x d_v), and several states per head with fixed different decay multipliers that share the existing
projections (multi-timescale read-out). New learnable scalars only (a gate per head), so the container grows by bytes,
not KB. Paid for with the ~5 h unused today plus any hours freed elsewhere.

**Why this and not more parameters.** Shipped bytes count twice and the size sweep (slot 28) says width is already
S-optimal, so time is the only free currency; known buyers of hours pay 20-26 KB/h. A larger recurrent state is one of
the few ways to turn CPU time into quality at a fixed container.

**Ceiling arithmetic.** Literature: larger recurrent state in hybrid attention models buys roughly 0.3-0.7 % of loss.
0.3-0.7 % of 1.4051 bits/token = 0.004-0.010 bits/token x 0.47 MB per 0.01 = 0.2-0.47 MB of S, minus nothing for
bytes (scalars only). Time: state update and read-out are O(H d_k d_v) per layer and token, small next to the
projections; a 4x key expansion is estimated at +10-20 % of transformer time (3-5 h), to be measured.

**What I deliberately do not assume.**
* That the current recurrent state is the right size (it was chosen jointly with parameter count, not at fixed bytes).
* That long-range memory is already saturated by SEMCACHE / the CPU models (their overlap is measured, not assumed).
* That the gain survives QAT and the coder's 0.77 pass-through: it is measured at L0 first and converted with the
  pass-through for hard bytes (0.51) as the pessimistic rate.
* That my architecture reading is right: if the model has no recurrent mixer with a growable state, or its state is
  reset every 2048 rows, the family is re-scoped or dropped.

**Falsifying experiment (first, <= 10 % of budget).** Function-preserving expansion of every KDA layer of a trained
parent (new features gated at exactly 0, so step 0 = parent), fine-tuned on the scaling ladder against an identical
control fine-tune of the unmodified parent with the same steps, seed and data. Kill line (to be written in
board/log.md before running): expanded arm better than control by < 0.002 bits/token (eval, same rung) => dead.

**Untried families (my list, written before reading the board).**
1. (this) zero-byte recurrent state expansion [dir 1], 0.2-0.47 MB.
2. Dictionary code assignment / grouping re-optimised for the transformer [dir 2], 0.1-0.5 MB.
3. Within-article coding order (trailer / infobox / categories before or after body), retrained, <= 0.1-0.2 MB.
4. Hourglass / token pooling in middle layers to cut transformer hours, then sell them [dir 1], < 0.3 MB (no buyer).
5. Zero-byte online-trained neural predictor (LSTM / hashed-context MLP) mixed in, bought with freed hours [dir 1], ~0.1-0.2 MB.
6. Program-size diet: ~298 KB of non-weight bytes per program, counted twice, ~0.1-0.3 MB.
7. Phrase entries in the word dictionary within the existing code space [dir 2], mostly time, uncertain.

## Result (2026-11-25, done): KILLED
xd −0.0012 ± 0.0009, xp −0.0021 ± 0.0006 bits/token predicted at full size (kill line −0.004); null path alone −0.0004
at k10; gates barely open; engine cost +2.7 h. Net ΔS +0.13…+0.18 MB at 85 KB/h. 3.8 GPU-h. docs/notes/56-state-expansion.md.
