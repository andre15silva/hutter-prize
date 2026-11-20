# Slot 15 — bit-exact systems speedup of the non-transformer CPU time (fresh explorer)

**Approach.** The leader spends ~22.9 h of its ~49 h on things other than transformer inference (text context
models 12.9 h, the rest ~10 h). Make that code faster *without changing a single output bit* (PGO/LTO/BOLT,
software prefetch of hash-table buckets one step ahead, data layout, removing recomputation). Freed hours are
then re-spent at the measured exchange rate (85–150 KB/h) or on a larger model.

**What I deliberately do not assume.**
* that the upstream build flags / code layout are already near what the hardware allows;
* that the CM time is compute-bound (it may be dominated by cache/TLB misses on multi-GB tables);
* that the time profile measured by others is the right breakdown at the function level.

**Falsifying experiment.** (1) `perf`-style profile of the leader binary on a slice: share of cycles stalled
on memory in the CM path. (2) PGO (+ LTO) build of the unchanged source, timed on the same slice, with
byte-identical archive. If the combined speedup on the non-transformer part is < 5 % (< ~1 h), the family is dead.

**Untried families (my list).** B memory efficiency of CM hash tables (2x-memory L1 ceiling); C explicit
near-duplicate article coding; D recurrent/linear-attention student replacing attention; E compression-tuned
tokenizer; (A int kernels and F hidden-state contexts appear taken by 08/14).

**Status 2026-11-20T11:40Z: negative, closed.** Prefetching (bit-2/5 buckets one bit early, the pending-update buckets,
the fast-weight column gather) is byte-identical but not faster beyond ±3-6 % noise (jobs 18376041, 18378450, 18378427).
The package's PGO recipe fails (E256) in our environment, so no fresh profile could be made; the shipped profile is worth ~5 % of run time.
Details: docs/notes/15-cm-speed.md.
