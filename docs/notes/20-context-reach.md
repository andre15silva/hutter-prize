# Slot 20 (fresh explorer) — context reach of the transformer

_2026-11-20. Code: branch `exp/20-context-reach` (worktree `$HP_WORK/wt/20`), directory `harness/slot20/`.
Evidence: `$HP_WORK/runs/20-reach/`. CPU only; one GPU arm written for the lead (section 5)._

## 1. Question
How much does the shipped transformer still gain from context reach (attention window), per layer, and is the
2048-position window of the four softmax-attention layers (3, 7, 11, 15) at the right point once its run time is
priced? Both directions: more reach (bits) and less reach (run time). The 12 KDA layers already carry a
whole-document state, and cross-document carry was measured negative by slot 10, so the only lever left in this
family is the window of the four softmax layers.

## 2. Method
* **Engine patch** (`patch_engine.py`): per-layer effective window `g_win_l[4]` in `van_row` of
  `src/tf1/opt/model_opt.cpp` (ring slot = t mod W_l, scan of min(t+1, W_l) slots) and a counter of attended slots per
  layer. With W_l = 2048 the patched build is **bit-identical** to slot 03's unpatched `row_ce_20` (1.385997 both).
  For windows > 2048 the build sets `ATTN_WIN = 4096` (ring and scratch sizes) and keeps the container's config check
  at 2048; with all windows at 2048 it again gives 1.385997.
* **Screen** (`row_win.cpp` = slot 03's faithful `row_ce` row screen with finer position buckets): deployed numerics
  (int4 weights, int8 activations/KV), true PPMd priors, side channels and inserted rows; 300 C40 documents, first
  8,192 fed rows each (1,423,022 scored rows). No retraining.
* **Stream weighting** (`win_table.py`): ΔCE per in-document position bucket, weighted by the full stream's share of
  scored rows (slot 03: < 256 2.3 %, < 512 8.1 %, < 1,024 19.9 %, < 2,048 36.9 %; the ≥ 2,048 part split 2048–4095 :
  ≥ 4096 by the full package's document lengths). Sample and stream-weighted ΔCE agree within 10 %.
* **Time**: attention = 5.9 h of the full run (slot 02 profile), split over the four layers and scaled by
  Σ_rows min(pos+1, W) over the full package's documents. Checked by a pinned, serial timing run (job 18381743,
  ABAB order): 2048 → 299.8 s (307.5, 292.0), 1024 → 259.7 s, 512 → 244.5 s on 1.51 M rows: 7.95 ns per attended slot,
  linear within 2 %. That puts slot-proportional attention at 7.45 h at 2048 on that node, so the 5.9 h basis is the
  conservative one.
* **Conversion**: 0.001 bits/token = 57 KB of S (task fact); freed hours at 85–150 KB/h (task fact; an upper bound,
  and only if the hours are spent again).

## 3. Results (no retraining; ΔCE stream-weighted, bits/token; + = worse)

| windows of layers 3/7/11/15 | ΔCE | ΔS from bits | Δ attention h | net KB at 85..150 KB/h |
|---|---:|---:|---:|---:|
| 2048 ×4 (shipped) | 0 | 0 | 0 | 0 |
| 2048,2048,2048,**1024** | +0.00106 | +60 | −0.64 | **+6 .. −36** |
| 2048,**1024**,2048,2048 | +0.00225 | +128 | −0.64 | +74 .. +33 |
| 2048,2048,2048,**512** | +0.00346 | +197 | −1.03 | +110 .. +43 |
| 2048,1024,2048,1024 | +0.00358 | +204 | −1.28 | +96 .. +12 |
| 1536 ×4 | +0.00536 | +305 | −1.20 | +203 .. +125 |
| 2048,2048,2048,256 | +0.00808 | +461 | −1.24 | +355 .. +275 |
| 2048,512,2048,512 | +0.01127 | +642 | −2.05 | +468 .. +335 |
| 1024 ×4 | +0.01832 | +1,044 | −2.56 | +827 .. +660 |
| 512 ×4 | +0.06221 | +3,546 | −4.10 | +3,197 .. +2,930 |
| layer 3 or 11 at 256 | +0.050 .. +0.058 | ~+3,000 | −1.24 | ~+3,000 |
| 2048,2048,2048,**4096** | +0.00251 | +143 | +0.94 | +223 .. +283 |
| 2048,2048,4096,2048 | +0.00322 | +183 | +0.94 | +263 .. +324 |
| 2560 ×4 | +0.00596 | +340 | +1.08 | +432 .. +502 |
| 4096,2048,2048,2048 | +0.02888 | +1,646 | +0.94 | ~+1,750 |
| 4096 ×4 / 3072 ×4 | +0.037 / +0.044 | +2,100 / +2,500 | +3.75 / +2.05 | > +2,400 |

Full table incl. all 23 arms: `runs/20-reach/win_18381250.txt`, `win_4096_18381458.txt`, `win_2048_18381732.txt`.

**Reading.**
1. **Without retraining, 2048 is a sharp optimum in both directions.** Extending any layer beyond its trained reach
   hurts (relative distances > 2048 were never seen in training; RoPE does not extrapolate). Shrinking costs bits in
   every layer; layers 3 and 11 use their reach heavily (256 there costs +0.05 bits/token), layer 15 least.
2. **The only no-retrain near-break-even point is layer 15 at 1024** (+0.0011 bits/token for −0.64 h): net +6..−36 KB,
   inside the error of the time conversion. Not a result.
3. **The decisive question is the trained curve**, which this screen does not measure: a model trained at a shorter
   window adapts. Upstream's only trained data point (neif 1.0, five models, full runs read at 39 %: 2048 vs 1024
   −48.6 KB, i.e. ≈ −125 KB of S over the whole stream, mixed) is ~8× smaller than the untrained transformer-alone
   damage here (+1,044 KB). If 2.0 behaves like 1.0, window 1024 costs ≈ 0.0022 bits/token for −2.56 h, i.e.
   **net ≈ −90 .. −260 KB of S** at 85–150 KB/h. 2048 → 2560 trained (neif 1.0: ≈ −33 KB for +5.5 % instructions,
   ≈ 12 KB/h) is far below the context models' rate, so at 2048 the window is already past the efficient point when
   time is binding. This is a claim to test, not a result.

## 4. What is credited (attempts.tsv convention: freed time is not credited)
* `20-win-shrink`: best untrained shrink (layer 15 → 1024): −60 KB (0.64 h freed, not credited).
* `20-win-extend`: best untrained extension (layer 15 → 4096): −143 KB − 0.94 h × 85 KB/h = −223 KB.

## 5. Next experiment (GPU, for the lead): window-1024 arm matched to the recovery control
* Files: `harness/slot20/gpu/full-s20-win1024.env` (and `-win1536.env`), templates `recovery_win1024.json` /
  `recovery_win1536.json` = `runs/l0-train-a/recovery/cfg.json` with only `overrides.window_size` changed
  (checked: the generated arm config differs from the control's only in name, out and window_size). Run with
  slot 05's machinery: `bash harness/gpu/growth/bind05.sh <slot> growth/arm.sh <env>` from `exp/05-growth`.
* CPU dry run (job 18381766): model builds at window 1024 (flash_attention_2), shipped warm state loads strictly,
  C40 loader works, first forward stops at the GPU-only kernel as expected. (The loader prints "window 2048": that is
  the package's bookkeeping value, not the model's window.)
* Cost: the control's epoch-16 evaluation is 1.386391 bits/token; one epoch ≈ 0.58 GPU-h on 4 A100 → **≈ 11 GPU-h to
  the epoch-16 evaluation**, then graceful STOP. WATCH_REF = recovery.
* Pre-registered verdict (ΔCE at e16 vs 1.386391, an upper bound of the converged gap): **< 0.0039 → pays even at
  85 KB/h; continue to 60 epochs and strict-evaluate at window 1024; > 0.0068 → dead** (break-even 0.0039–0.0068 for
  2.56 h at 85–150 KB/h); in between: per-layer windows (keep 3 and 11 at 2048, needs a per-layer window in
  `arch.py`'s block mask), which the untrained screen ranks best.
* Shipping it needs only `ATTN_WIN = 1024` in the engine and the retrained container (same size); the freed ≈ 2.6 h
  (≈ 3.2 h on our nodes) must be spent elsewhere (05's wider MLP or the context models) to be worth anything.

## 5b. Outcome of the GPU arm (job 18382148, submitted by the lead) — dead
* Full package, bf16 in-sample CE, matched to the recovery control: **e4 1.413204 vs 1.406303 (+0.0069); e16 1.394422
  vs 1.386391 (+0.0080)**. The gap widens with training. Above the pre-registered kill line (+0.0068); stopped
  gracefully at e17 (`train/STOP`), ≈ 10 GPU-h. The trained model keeps ≈ 44 % of the untrained damage (+0.0183);
  neif 1.0's small trained 1024-vs-2048 gap does not transfer to 2.0. ΔS ≈ +456 KB of bits for ≈ 2.6 h freed.
* Watcher: `watch.py` reads `<ref>/train/log.jsonl`; the recovery run has `log.jsonl` at its top level, so the reference
  is a shim `runs/20-reach/ref-recovery/train/log.jsonl` (symlink), also written to the arm's `watch/ref`. No events.
* Per-layer follow-up written, not run: `full-s20-w2121.env` (layers 3/11 at 2048, 7/15 at 1024 via the trainer's native
  `window_size_multipliers`; dry run 18384315 OK). Expected at 44 % retention ≈ +0.0016 vs break-even
  +0.0019..+0.0034 → at most −20..−100 KB, only if the freed 1.3 h are reused. Low priority; kill line +0.0034 at e16.

## 5c. Attention skip threshold (relevance-limited reach) — dead
The engine's own `skip_threshold` (job 18382157, pinned serial): thr ≥ 10 identical bits, 8 +0.00006, 6 +0.050,
4 +0.30 bits/token; **no measurable time saving at any threshold** (284.8–302.1 s for all arms incl. exact): the QK
scan is unchanged and the kept set stays dense wherever the bits survive.

## 6. Families considered (written before reading the main line)
1. Integer inference numerics (taken by 08). 2. Comp9-only conditional coding of its weight copy given enwik9
(≤ ~100 KB; killed on paper by slot 09's F4 in its strong form). 3. Memory reallocation (16). 4. Larger vocabulary
(fewer rows; ~1 MB, GPU). 5. **Context reach (this slot)**. 6. Near-duplicate edit scripts (18). 7. Multi-token heads
(near 19 / 13).
