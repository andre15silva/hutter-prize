# Slot 83 (fresh explorer, Dec 4, CPU-only): how predictions are combined and where the hours go — closed

_Lens given by the lead: the mixer, SSE/APM and final probability path; where the 49 h go; what the coder throws away.
Evidence: `$HP_WORK/runs/83-coldstart/` (scripts `blockgain.py`, `analyze.py`, `harm.py`; outputs `*_1MB.tsv`,
`ship_100KB.tsv`, `s83-harm-18593342.out`). CPU used: < 0.1 core-h (jobs 18593330, 18593342; 18593340 cancelled before
it ran). GPU: none._

## Claim and collision
First pick (written before reading the repo): the CPU stack (mixers, APMs, context tables) starts empty at byte 0 and
pays a warm-up cost; remove it at zero bytes by priming every adaptive part on text the shipped transformer generates at
start-up. Deliberately not assumed: that 10^9 bytes makes learning cost negligible; that a warm start must be shipped.
After claiming, the slots showed slot 11's item G (semi-static priors, weak negative) and slot 37's withdrawn claim: same
ceiling. Withdrawn, then measured exactly anyway because slot 11's evidence was weak.

## 1. Cold-start deficit of the CPU stack: none (exact)
Per-1-MB blocks of existing per-byte L1 dumps (shipped 0–149.8 MB, job 18398058; p2l2x20 0–49.6 MB, job 18398061).
Relative gain of the full coder over the transformer alone, (tf − fin)/tf:

| stream MB | 19 | 20 | 21 | 22–30 | steady median ≥ 30 MB |
|---|---:|---:|---:|---:|---:|
| all bytes (shipped) | 8.0 % | 5.1 % | 6.4 % | 2.5–3.2 % | 3.18 % |
| prose only | 3.3 % | 2.3 % | 4.7 % | 1.4–1.9 % | 1.91 % |

The stack gains *more* on the first article megabytes than later: it has already warmed on the 13 MB metadata zone and
the redirect block. Deficit over 19–30 MB: −6.7 KB vs the steady median, ≤ 1.0 KB vs its 25th percentile (p2l2x20:
−10.7 / ≤ 0.9 KB). Kill line 0.1 MB, missed by 100×. **Priming (shipped or generated) has nothing to remove.**

## 2. Decoder-computable byte groups where the stack loses to the transformer: none (exact)
Groups = class of the position × token type of the previous byte × match-length bucket × type of the match model's
predicted byte (all causal; a first version grouped by the realised transformer cost, which is not decoder-computable,
and was cancelled). A static switch to the transformer alone in every group where the final coder is worse would save
**73 B** over 130.9 M article bytes (shipped) and **83 B** over 30.7 M (p2l2x20). Kill line 0.3 MB. Consistent with slot
45's hindsight bound (≤ 0.011 %).

## 3. The rest of the list, dead by reading (ceilings in bytes of S)
* Rules: "if comp9a.exe = decomp9.exe the 2× can be reduced to 1×" (hrules.htm, re-read Dec 4) still counts the program
  twice (comp9a + decomp9). No route to counting weights once.
* Bit-exact transformer speedups (LUT / int4-packed streaming): the engine is hand-tuned AVX2 with a packed-int4 path
  already, and slot 08 found batched matmuls near the compute floor. Hours have no buyer above ≈ 52 KB/h anyway (slot 06).
* Token-level product of experts instead of per-bit mixing; mixing regret on near-deterministic bits; surprise-history
  selectors: all inside slot 45's hindsight bound over the 24 final-mixer inputs (≤ 0.011 %) and slot 17/49 (≤ 0.05 %).
* Retrieval rows as an hours buyer: slots 10, 53 (previous-document view −0.039 %), 54 (row screen), 78.
* Copy codes for repeated spelled words: slot 75 measured repeats at 1.2 bits within 4 KB.
* Per-class end-stage (BITLSTM) sets: ≤ 0.15 MB by arithmetic (BITLSTM is worth ≈ 1.1 % in all; slot 11 found wider/richer
  sets overfit or lose on time).
* "Hour harvest" from small components (SSE −0.01 % for ≈ 0.25 h, small CM models ≈ 2 h): ≤ 0.1 MB net at the buyer
  rates on the board, and slot 06's family.

## Reading
In this lens nothing reaches 0.3 MB. The combination path is at its bound, the CPU stack has no warm-up loss, and hours
are not the binding resource for S — weight bytes are (slot 28/45). The one real use of freed hours today is insurance
for the combined candidate's 52.6 h projection, not bytes.

## What I would try next
Nothing in this lens. If the lead wants hours as insurance, the cheapest bit-exact ones on the board remain slot 08's
speculative batching (1.5–2 h) and a fresh PGO profile collected through the real `-e` path (slot 15: the shipped
profile is worth ≈ 5 %, i.e. ≈ 2.5 h, and the combined candidate's binary may not have a matching one).
