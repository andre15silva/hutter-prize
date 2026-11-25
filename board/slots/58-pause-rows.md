# Slot 58 (fresh explorer): extra transformer rows as a time-to-bits converter at fixed weight bytes

Claimed 2026-11-25.

## Approach
Weight bytes are the binding resource; run time has slack (≈ 5 h unused, more freeable). Give the transformer more
computation per coded byte without more weights by adding **uncoded rows to its sequence**: learned "pause" rows
(a fixed input token, no prediction coded) inserted before the positions that carry most bits (e.g. word starts),
or finer units at those positions. Each extra row adds a KV slot and a full forward pass of parallel computation
that later rows can attend to. This is not looped depth (25: same rows, repeated layers), not early exit (13), and
not inserted *content* rows (10/14: retrieved text); the inserted rows carry no information, only compute.

Ceiling: +15–20 % rows (≈ 4–5 h of the 54.5 h limit, inside today's slack) buying 0.4–1 % of transformer bits
⇒ 0.26–0.66 MB of S (0.01 bits/token = 0.47 MB at the coder). Weight cost: one embedding row (≈ 0 bytes).

## What I will deliberately not assume
* that run time is worth little because existing CPU components saturate: the buyer here is the transformer itself;
* that "more compute at equal parameters does nothing" (25's looped depth) transfers to extra sequence positions;
* that the current tokenization is the right number of rows per byte when bytes, not time, bind;
* that pause rows must be uniform: placement (hard positions only) is part of the design.

## Falsifying experiment (≤ 10 % of budget)
Ladder-scale fine-tune from a trained parent (slot 33 tool): arm A inserts a pause row before every word start,
arm B is the same fine-tune without pause rows (equal steps, equal data). Compare bits per coded token on the
held rung. Kill line (pre-registered in board/log.md before the run): improvement < 0.3 % of bits/token at equal
coded tokens, or < 0.15 % per 10 % of added rows.

## Untried families (my list)
1. this one (pause / finer rows at hard positions);
2. faster transformer arithmetic (int8 activations × int4 weights, VNNI/LUT kernel) to free 8–13 h;
3. zero-byte online-trained token-level second neural model on frozen transformer states;
4. different views for CM (raw text) and transformer (dictionary stream);
5. canonicalised stream for the transformer + CPU-coded exceptions;
6. rotated-basis (Hadamard) int4 QAT;
7. bits-back over alternative dictionary parses;
8. longer retrained attention reach bought with freed hours.
