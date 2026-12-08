# Slot 92 — training/inference context match (round 5, theme: training recipe)

## Approach
The transformer is trained on windows of the training package and then run by the coder over the whole stream.
Find every place where the *conditions* under which a training token's loss is computed differ from the conditions
under which the coder pays for that token: context length seen by the softmax layers and by the recurrent (KDA)
state, where windows start, how often each position-in-document is represented in the loss, what precedes a window
(resets, inserted rows), and whether the training package is the same token stream the coder feeds. Then estimate,
by exact computation on the shipped model, how many bits/token the coder pays because of the mismatch, and what a
matched recipe (same compute) would recover.

## What I deliberately do not assume
* That the training windows reproduce the coder's context (length, reset points, state carried in).
* That per-position loss is flat beyond some short warm-up (the recurrent state may keep improving or degrade
  past the trained length).
* That the training package and the coder's transformer input are the same stream.
* That a fix needs more compute: a matched recipe re-weights the same number of tokens.

## Falsifying experiment (≤ 10 % of budget)
Read the trainer's window sampling and the coder's run loop. Then, on CPU, evaluate the shipped int4 model's strict
per-token CE as a function of (a) position in document and (b) context length available, on a slice of the real
stream, run once with the coder's context and once with the training-window context. Kill line: if the CE gap
between the coder's condition and the training condition, weighted by where the coder's tokens lie, is
< 0.002 bits/token *and* tokens beyond the trained length show no degradation trend, the family is dead
(≤ 0.1 MB even if fully recovered).

## Untried families (from my pre-claim list)
2. Share of the schedule run int4-aware (QAT earlier/longer at the same total compute).
3. Latent-weight averaging (EMA/LAWA) at the end of QAT before rounding (≈ 45–135 KB ceiling).
5. Importance sampling of hard documents / batch-size and step-count re-tune (efficiency only; capped by slot 68).
6. Training package vs coder stream identity (folded into this slot's first check).

## Status 2026-12-08T12:10Z — done
Family 1 dead by reading (board/log.md 10:40Z). Family 2, dormant MLP units / ReDo recycling: measured dead (0 of 16,384
neurons fire on < 1 % of rows in b80w_fin or parent2; jobs 18650439/40). No training-recipe family with a plausible
0.3 MB ceiling found; write-up docs/notes/92-context-match.md. CPU ≈ 1 core-hour, no GPU.
