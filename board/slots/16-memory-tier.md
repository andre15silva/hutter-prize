# Slot 16 (fresh explorer): memory as the binding resource, and the 100 GB temp disk as a second tier

**Approach.** The leader sits at 9.77 GiB of a 10 GB limit, so RAM is a binding budget just like CPU time, but
nobody prices it. Measure the marginal bytes of S per GiB for each large memory consumer (context-model hash
tables, match/SEMCACHE stores, transformer state), on prefix runs with table sizes scaled to emulate full-file
load. Then (a) move memory from low-value to high-value consumers, and (b) if some consumer is still steep at
the margin, give it a disk-backed tier on the 100 GB temp disk (mmap'd cold tier, prefetched or written
sequentially), which the rules allow and the leader does not use.

**What I deliberately do not assume.**
* That the current memory split between components is near-optimal (it was likely set by fitting under 10 GB).
* That disk is useless for a compressor because hash-table access is random (some stores are append-only or
  have locality; that is measured, not assumed).
* That a prefix run measures memory effects faithfully (table sizes are scaled with the prefix to emulate load;
  the scaling assumption itself is checked at two prefix lengths).

**Falsifying experiment.** L1 prefix runs of the unmodified build vs. builds with each large consumer's memory
halved (and doubled where it fits), table sizes scaled to the prefix. If halving the largest consumers costs
< ~30 KB extrapolated to enwik9, the slope at the margin is too flat and doubling via disk buys less: family dead.

**Untried families (mine, in order).**
* Encoder-side per-article latent code sent as side info that conditions the transformer (needs GPU training).
* Skeleton-first coding order (titles / link targets / section headings coded before body text).
* Multi-token per forward pass (one full pass per 2 tokens + cheap conditional head) — near slot 13's early exit.
* Token-space (product-of-experts) mixing of transformer and CM distributions instead of bit-space.
* Content-class cost audit (where the bits go, by region type) to find anomalously expensive classes.
* Compressor trains the weights itself on CPU so they ship once (time-infeasible: ~60 h for one epoch).

**Correction (2026-11-20T10:30Z, after claiming).** "The leader does not use the temp disk" is false: PPMd's heap is a
14,000 MiB sparse file `ppm.page` paged through a frame pool (`src/models/ppmd.cpp` l.47-50, 169; `ppmd_page.h/.cpp`),
and the pool takes whatever RAM is left under the 10 GiB clamp (output-neutral, so pool RAM buys only time). SEMCACHE's
2.2 GB is carved out of that pool (`ppmd_page::raum`). Part (b) is therefore reduced to: is any *other* store worth a
disk tier (SEMCACHE's re-rank reads are random 64 B keys, so probably not). Part (a) stands and is being measured:
SEMCACHE capacity in bytes vs PPMd paging time (jobs 18376265-268, 18376280).
