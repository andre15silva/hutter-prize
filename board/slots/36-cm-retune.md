# Slot 36 (fresh explorer, 2026-11-24): the CM stack as a residual learner of a fixed transformer (retuned learning dynamics)

**Approach.** The CPU context-model stack (counters, state maps, mixers, SSE/APM, LSTM) is inherited from the
paq/cmix lineage, whose adaptation constants were chosen for a stack that predicts *alone*, on smaller files. In the
leader the dominant expert is a transformer that has already memorised enwik9; the CMs only matter where it is wrong.
The optimal learning dynamics of a residual learner differ (faster adaptation, different confidence limits, different
mixer learning rates and selector contexts, different SSE rates). I re-tune constants that do **not** change run time
(rates, limits, initialisations, mixer/SSE step sizes and contexts) by black-box search on L1 slices of the real coder
stream, with the transformer present, and check transfer across slices and slice lengths.

**What I deliberately do not assume.**
* That the inherited constants are near-optimal for the transformer-present objective (measured per constant).
* That gains on a short slice transfer to the full file (slice-length and slice-position transfer is measured).
* That run time is free: only constants with zero run-time effect, or a measured one, are moved (not slot 06's lever).
* That a constant which does nothing alone does nothing in combination (a joint search is run after the 1-D scan).

**Falsifying experiment.** One-at-a-time sensitivity scan of ~20-30 run-time-neutral constants on an L1 slice
(exact bytes). If no single change gives >= 0.02 % of the slice and a greedy combination gives < 0.05 %
(< ~40 KB at full size), the family is dead.

**Untried families (mine).**
1. Numeric format of transformer inference (integer kernels): taken by 08.
2. Recurrent / state-space hybrid for unbounded memory at equal bytes/time: 0.3-1.5 MB, GPU ladder rung.
3. Non-weight program bytes (~0.3 MB x2): strip components whose payload value < 2x their code bytes: 0.05-0.2 MB.
4. Semi-static archive-only tables computed by comp9 from enwik9 (counted once): <= 0.1-0.3 MB.
5. Bits-back on the archive copy of the weights: <= ~0.2 MB.
6. Content-category accounting -> parse-state models for the worst category: 0.1-0.5 MB.
