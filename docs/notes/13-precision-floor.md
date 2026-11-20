# Slot 13 (fresh explorer): precision floors, then early exit — both negative

Branch `exp/13-precision-floor` (worktree `$HP_WORK/wt/13`), code in `harness/explore13/`, engine hooks under
`-DHP13_EXIT` in `compressor/src/tf1/opt/model_opt.cpp`. Evidence in `$HP_WORK/runs/13/`. CPU used: about 15 core-hours.

## Families considered before reading the main line (ceilings were guesses at that point)
1. Precision floors between models and coder (clamps, 16-bit p, range-coder precision): 20-350 KB. **Measured, dead.**
2. Integer-arithmetic transformer inference: 1-2 MB. Already slot 08.
3. Conditional computation in the transformer (activation sparsity, early exit): 0.3-1 MB. Sparsity already in the
   leader (sparse relu² down projection). **Early exit measured, dead.**
4. Disk as memory (100 GB temp disk): 50-300 KB. Leader's PPMd already pages a 14 GB sparse file.
5. Transformer hidden state as a context for online CM models: 0.2-1 MB. This is the leader's SEMCACHE.
6. Encoder-side per-article latent (side info about the future): 0-0.6 MB. Slot 14 measured no cold-start excess
   at page starts, which removes most of the reason for it.
7. Constant-cost-per-token architecture: 12 of 16 layers are already KDA linear attention.
8. Link-target / title dictionary: slot 14, dead (-10..-20 KB).

## 1. Precision floors (dead)
The leader already codes a 32-bit probability through a floor stage (`src/floor_stage.h`) and the SEMCACHE end
stage. `coder_sim.c` replays the leader's interval split (`floor_stage::Mid`) with carry-less byte renormalisation
on 1e8-bit synthetic streams with known p. The coder's overhead over the quantised ideal is 1e-6 to 4e-6 relative,
under 0.4 KB on 85 MB. 16-bit quantisation costs 0.0001-0.03 %, at most about 10 KB, which agrees with slot 11's
bound. Nothing to gain.

## 2. Early exit on confident rows (dead)
**Idea.** Read rows where the PPMd prior is already confident skip the expensive part of the upper layers. Mode 1
skips the MLP. Mode 2 skips the MLP and the mixer outputs, but keeps the K/V ring insert and the KDA state update,
so later rows still see the row. The freed time would be worth 85-150 KB/h.

**Measurement.** CPU replay with the entry's engine and deployed numerics, on 300 C40 documents (1,423,022 scored
rows, seed 1, `row_exit.cpp`). Rows are flagged by PPMd prior max >= thr or by match class >= 4.

| flagged rows | share | baseline bits/row | exit L>=14 | exit L>=12 | exit L>=8 |
|---|---:|---:|---:|---:|---:|
| prior >= 0.99 | 12.3 % | 0.024 | 0.048 | 0.094 | 0.331 |
| prior >= 0.9 | 31.4 % | 0.106 | 0.186 | 0.254 | 0.511 |
| match class >= 4 | 22.4 % | 0.567 | 0.757 | 0.906 | 1.257 |

(transformer alone, mode 2; mode 1 at L=12 loses the same as mode 2, so the MLPs carry the loss.)

* **Mixer proxy** (job 18375677): best static linear mix of the transformer and the PPMd prior on the flagged rows.
  For prior >= 0.99 the cost goes from 4,190 bits to 7,068 bits (L=14) or 8,310 bits (L=12), +0.0165 and +0.0236
  bits per flagged row. Over the whole sample that is +0.00202 bits/token, **about +115 KB of S** at L=14.
* **Time** (job 18375950, serial, one process at a time): skipping layers >= 12 on 30 % of rows gives **no measurable
  saving**, inside the ±3 % run-to-run noise, so at most about 25 µs per flagged row. The upper layers still do the
  AttnRes depth-mix reads, the norms, the KDA k/v/gate/beta projections and the state updates.
* **Ceiling even for a perfectly trained exit** (zero loss): 30 % of rows × ≤ 25 µs × 487 M rows ≤ 1 h, worth
  ≤ 85-150 KB. The zero-shot loss is 3-5x the time value after the mixer proxy, and 8-13x for the transformer alone.
  An exit-training GPU run is not worth it.

## What I would try next (not done)
* Exits only pay if a skipped row also skips the K/V and state work. That means the row leaves the upper layers'
  context, which is slot 10's family ("dropping classes of inserted context rows") applied to coded rows. The tables
  above show the price: the L>=8 arms lose 0.3-0.5 bits per flagged row.
* None of my eight families survives the leader's existing design. The leader already has a floor stage, a kNN
  memory, linear attention, sparse kernels and a paged PPMd.
