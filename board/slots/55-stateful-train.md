# Slot 55 — train like you deploy: recurrent state across window boundaries (fresh explorer)

## Approach
At coding time the transformer runs once over the whole ~487 M-token stream: its linear-attention (KDA)
state and its attention cache keep flowing across window and (probably) article boundaries. If training
used independent windows that each start from a fresh state, the shipped model never learned to use, or is
even hurt by, memory older than one training window. Training with carried state (truncated BPTT across
consecutive windows in coded order, Transformer-XL style), or otherwise matching the deployed state regime,
costs zero bytes and zero run time. Ceiling arithmetic: slot 20 measured that retraining the attention window
1024 -> 2048 is worth 0.008 bit/token (≈ 0.46 MB); usable memory beyond one window for long articles plausibly
0.005–0.02 bit/token = 0.23–0.94 MB of S at 0.47 MB per 0.01 bit/token.

## What I deliberately do not assume
* That the trainer and the coder treat state the same way (I will read both, not trust descriptions).
* That "longer memory" helps: the deployed model may be fine with reset state; the reset-vs-carried eval decides.
* That SEMCACHE / CPU match models already capture everything beyond the window (pass-through may be low).
* That a fine-tune from the parent is enough; nor that it needs a run from scratch.

## Falsifying experiments (cheap first)
1. Read the trainer and the coder's state handling. If training already carries state the way the coder does: dead.
2. Shipped model on a slice of the real stream: state carried (as deployed) vs reset every training-window /
   every article. If carried ≈ reset and carried-state training cannot change that (see 3), dead.
   Kill line (pre-registered in board/log.md before running): the best achievable carried-vs-reset gap,
   measured or bounded, < 0.006 bit/token on the slice ⇒ dead.
3. Ladder-scale fine-tune from the parent with carried state vs the same fine-tune with fresh state (control).

## Untried families I listed (not claimed)
* B (dir 1) parameter-free expansion of linear-attention state (fixed key feature maps, zero-init) bought with the
  free ~5 h; ceiling 0.1–0.3 MB.
* C (dir 2) finer stream: spell out rare dictionary codes so the transformer spends more FLOPs per byte (slot 34's
  coarse-unit loss suggests compute per byte pays); ceiling 0.3–1 MB gross minus 3–5 h.
* D (dir 1) top-branch ensemble: last k layers duplicated as a cheap delta trained for diversity, mixed in the coder.
* E (dir 2) skeleton-first order inside an article (hoist headings / link targets / rare entities).
* F (dir 2) number representation transform (length / magnitude prefix); dead if digit bytes < ~8 MB of S.
* G program-bytes audit: 297,935 non-weight bytes in comp9 (x2 ≈ 0.6 MB of S).
* H data-derived tables shipped once in the archive and consumed by the transformer (MDL says ≈ 0).

## 2026-11-25T12:20Z — family A killed by reading the trainer (board/log.md); now on family C: "spell"
Upstream's loader trains whole documents (≤ 2^17 rows, the coder's own cut) as single varlen sequences, so KDA state
and attention restart at the same boundaries in training and coding. Nothing to unlock.

**Family C (claimed now): spell out rare dictionary words — more rows per byte as the zero-byte buyer of hours.**
Slot 34 measured that a *coarser* unit (one row per dictionary code) loses +1.22 % bits/byte at equal parameters,
growing with size and epochs; the literature it cites says finer units win at equal parameters. The opposite move,
taking the rare words (bands 3+4, ranks ≥ 3920) out of the dictionary so they are spelled in letters (the transform's
own rules: case marks, partial-word prefix codes ≥ 7 letters), costs zero bytes and +85.8 M rows (+17.6 %, job
18477334) ≈ +7.3–7.8 h, of which 5.3 h are unused today. Distinct from slot 52 (same words, same code lengths, new
assignment) and slot 34 (coarser units). Not assumed: that more rows help (slot 22: removing 13 % space rows was
≈ neutral); that the PPMd prior and CPU models are indifferent (they are not in the proxy; L1 needed if the proxy passes).
Kill line and proxy design: board/log.md, 2026-11-25T12:45Z entry. Code: exp/55-spell `harness/explore55/`.

## Status 2026-11-25T17:51Z — done
Family A dead by reading (no job). Family C (spell bands 3+4) dead: P2 +0.01/+1.03 %, P3 +1.29 % in-sample vs
kill line −0.78 % (jobs 18477339/40/90/91). Write-up docs/notes/55-spell.md. ≈ 0.9 GPU-h, 0.1 CPU core-h.
