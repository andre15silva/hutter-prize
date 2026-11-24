# Slot 37b (research): Ex-Girlfriend 2.0 and cmix-neif 3.1, and what stacks on p2l2x20

_2026-11-24. Reading of the two newest forks, plus one short CPU timing check on our nodes (section 4). No full
runs, no GPU. Paths: `EG2` = `U/ex-girlfriend` at `origin/HEAD` 3748576 (read via a detached worktree, the local
branch is untouched), `N2` = `U/cmix-neif-2.0`, `N31` = `U/cmix-neif-3.1` at 6ca2864,
`U = /proj/assert-berzelius/users/x_andaf/hutter-prize-work/upstream`. "(inference)" marks a judgement of this note;
everything else is quoted from a file or measured by us._

## 0. Answer in one paragraph

Ex-Girlfriend 2.0 (R. Landay, LTCB S = 93,040,255) changes **only CPU-side settings of cmix-neif 2.0**:
the SEMCACHE search geometry (six constants), **two more SEMCACHE instances** (keys: transformer layer 12; release key
with another seed), the fast-weight head on 12 MLP blocks instead of 4, and no periodic BITLSTM state reset. No weight,
container, transformer, preprocessing or coder change; nothing was trained. It is −377,960 B of payload, −348,701 B of
S after a +14.6 KB larger program in each of the two files. The memory overrun (24.3 GiB) is entirely the caches: three
instances at the widened geometry are 3 × 6.16 GiB (computed from `semantic_cache.h`). The time overrun (≈ 95 h) is
mostly the three widened caches (≈ 2/3), then the fast-weight extension on 12 blocks (measured here at ≈ +4.5–6.8 h,
about twice EG2's estimate), then no PGO. **What fits the limits on top of p2l2x20** is the BITLSTM change (free, but
we measured that ≈ 60 % of its gain sits in the metadata block: ≈ −2 to −8 KB), the search half of the widening (16
probes, re-rank 512: no RAM, ≈ +1 h), and one extra cache keyed on layer 12 at the release geometry (+2.05 GiB, measured
to fit under the clamp by emptying the PPMd page pool; ≈ +1.8 h incl. unmeasured paging). EG2's own numbers do not
isolate any change at full length; the honest value of that subset is **≈ −135 KB of S, band −80 to −220 KB** (section 5),
i.e. p2l2x20 + subset ≈ **93.12 MB (93.03–93.17)**, still 0.57–0.72 MB short of the award line 92,455,066. cmix-neif 3.1 (O. Dreval) is a projection, not a result: its −2.42 MB is
a data-free lossy snap of the 2.0 weights that we measured at +1.0 bits/token (+55 MB) on 2026-11-18; nothing in it is
worth porting except possibly two small output-neutral memory fixes.

## 1. Ex-Girlfriend 2.0: what it is

| | bytes | source |
|---|---:|---|
| `archive9` | 88,983,124 (decoder stub 198,577 + container 3,744,629 + payload 85,039,910 + trailer 8) | EG2 `verification/result.json:19-27`, `README.md:138-144` |
| `comp9` | 4,057,131 (neif 2.0: 4,042,564; +14,567) | `result.json:29-31`; `README.cmix-neif.md` result table |
| S | **93,040,255** (−348,701 vs 93,388,956) | `verification/encode.log` ("total (comp9 + archive9): 93040255 B"); LTCB row "93,040,255 340598 342467 24290" |
| payload vs N2 | −377,960; stub +14,692 | `README.md:140-142` |
| compress / decompress wall | 340,598 s (94.61 h) / 342,467 s (95.13 h), user 329,853 s, sys 12,486 s (decode) | `README.md:108-114`, `verification/decode_receipt.json` |
| peak RSS | 25,473,304 KiB (24.29 GiB) / 25,449,428 KiB | same |
| machine | Threadripper 3970X (Zen 2), shared server, `nice -n 10`, T not stated | `README.md:116-121`, `encode.log:2` |
| build | `PORT_ENTRY 1`, **no PGO** ("upstream profile no longer matches 44 changed functions"), LTO kept | `README.md:415-433` |
| weights | neif 2.0's container and BITLSTM weights, unchanged; "No model was trained for this release" | `README.md:157-162`, `:440-441` |
| claim | LTCB only; "not a Hutter Prize entry" | `README.md:13-18`, `:444-446` |

The source diff against the neif 2.0 tarball is confined to 23 files (`verification/upstream_diff.patch`, 5,480 lines;
checked here with `diff -rq` against `U/cmix-neif-2.0`: same file list). About 4,000 of the added lines are research
switches that the shipping build forces back to release defaults (`README.md:390-402`, `src/cmx_meas.h` `EntryApply()`).

## 2. Every change against cmix-neif 2.0

EG2's only per-change numbers are encoder-only screens on the **first 50 MB of the 501 MB coder stream**, one run each,
"run-to-run perturbation floor is about ±200 bytes", and "**Do not add the rows to predict full-corpus savings**"
(`README.md:224-240`). The first 15.3 MB of that window are the metadata blocks and the text start, where SEMCACHE does
not run and the transformer only from 13.0 MB on, so the screen covers ≈ 35 MB of text, ≈ 7 % of the text
(computed from landscape §1.2).

| # | change (code) | 50 MB screen (EG2) | full-stream bytes | run time | RAM | evidence |
|---|---|---:|---|---|---|---|
| 1 | **SEMCACHE geometry**: kM 15→63 entries/bucket, kFlip 3→15 extra buckets/table (4→16 probes), kNLog 24→25 (key ring 2^25), kWhLog 25→26 (history 64 MiB), kPre 128→512 re-ranked, kDedupLog 9→10 | −5,573 | not isolated | "more lookup time" (not measured); ours: section 4 | +4.11 GiB per instance (computed: bucket index 16·2^18·63·16 B = 3.94 GiB vs 0.94; key ring 2 GiB vs 1; val/epos/hist +0.11 GiB); EG2 screen peak "about +2.2 GiB" (index not yet touched in 50 MB) | `src/semantic_cache.h:59-119`, `README.md:226,242-264` |
| 2 | **second SEMCACHE instance keyed on layer 12** (depth-mixed input of layer 12 copied in the forward pass; own projection, SimHash, ring, end stage; +1 layer-0 input, +1 final-mixer column, +1 end stage) | −5,323 alone; −10,675 with #1 | not isolated | not stated | +2.05 GiB at release geometry, +6.16 GiB at #1's (computed) | `README.md:227,266-302`, `src/cmx_meas.h:543-569`, `src/predictor.cpp:2050-2100`, `src/tf1/opt/model_opt.cpp` (key copy) |
| 3 | **third instance on the release key, other seed** (`0x5EC0CAC4E2 ^ k·0x9E3779B97F4A7C15`) | −508 on top of #1+#2; −1,123 over the warm part | not isolated | not stated | +6.16 GiB at #1's geometry | `README.md:228,272-277` |
| 4 | **fast-weight head on blocks 4–15** (12 blocks) instead of 12–15 | −2,355 vs 4 blocks (8 blocks −1,985; 16 blocks −2,385) | not isolated | "about 3 h per direction at cmix-neif 2.0's speed (estimated)"; ours: section 4 | +6 KB of float state per block (fw arrays) + 0.79 MB `fw_dW` per block (12·1024·192·4 B = 9.4 MB in all; computed) | `README.md:229,304-326`, `src/tf1/opt/model_opt.cpp:468-527` |
| 5 | **BITLSTM state not reset every 1,024 bits**; reset only at the weight-set switch (`BITL_SEQ=0`) | −1,218 | not isolated | "none measurable" | 0 | `README.md:230,328-355`, `src/bit_head.cpp:973-985` |
| 6 | research code compiled in + no PGO | — | +14,692 B stub, +14,567 B comp9 (≈ +29.3 KB of S) | no PGO: not stated by EG2; our slot 15 puts the shipped profile at ≈ 5 % of run time | — | `README.md:398-400,420-427` |
| 7 | packer cut check `cut_dpath.py`: NameError fix + "rule 4a" | — | 0 ("The unmodified check also passes on the shipping build") | — | — | `README.md:404-413` |
| | **all, full enwik9** | (sum of rows ≈ −14.8 KB) | **−377,960 payload, −348,701 S** | 94.6 h / 95.1 h on their host | 24.29 GiB | `README.md:231`, `result.json` |

Ratio full / 50 MB screen sum ≈ 25.6 (computed), against ≈ 14 for a change whose gain is uniform over the text. EG2
says why: "the caches pay more as they fill, so 50 MB screens under-read them" (`README.md:235-237`).

**A split of the −378 KB (not measured by anyone; inference).** Two bracketing allocations:
(a) every row scaled by the same ×25.6: geometry −143 KB, layer-12 cache −136 KB, release-key cache −13 to −29 KB,
fast weights −60 KB, BITLSTM −31 KB. (b) fast weights scale like a uniform text gain (×14: −33 KB), BITLSTM as
measured in section 4 (761 of its 1,218 B are in the metadata block: ≈ −5 KB), and the three caches take the rest,
≈ −340 KB, split by their 50 MB ratio ≈ −165 / −155 / −15 KB. Our own linear
extrapolations of narrower SEMCACHE changes from 10–20 % runs (slot 06 semdeep −26 KB; slot 16 idx2 −31…−37 KB,
ring2 −6…−8 KB) sum to −64 KB for pieces whose 50 MB effect (−3.7 KB at 9.9 %) is two thirds of EG2's #1 (−5.6 KB),
so a full-stream value of #1 near −95 KB is also consistent with our data. **Band for #1: −90 to −165 KB; #2:
−60 to −155 KB; #3: −10 to −30 KB; #4: −25 to −60 KB; #5: −2 to −8 KB (section 4).** These do not have to add to −378 KB.

### Why 24.3 GiB (computed, cross-checked)

Per instance at the widened geometry: key ring 2^25·64 B = 2.00 GiB, value bytes 32 MiB, positions 128 MiB, history
64 MiB, bucket index 3.94 GiB: **6.16 GiB**; three instances 18.47 GiB. `SemInit`/`CmxSem2Init` memset every table at
the first stream byte after `ppmd_page::raum()` (`src/predictor.cpp:958-985`, `:2058-2085`), so the tables are
resident from the start. `raum()` shrinks the PPMd frame pool to make room under the 10 GiB clamp
(`src/models/ppmd_page.cpp:223-345`); the pool cannot go below `DYN_MIN_MIB` = 64 MiB (`ppmd_page.h:32`), so beyond
that the clamp is simply exceeded. 24.29 − 18.47 − 0.06 = **5.76 GiB** for everything else, which implies a PPMd pool of
9.75 − 5.76 − 2.05 ≈ **2 GiB in neif 2.0** (computed; the pool is clamp-bound there, RSS 9.77 GiB). Section 4 measured
that one extra 2.05 GiB cache leaves RSS at the clamp, so the pool is ≥ 2.05 GiB; the two agree within the ≈ 0.1–0.2 GiB
of buffers this arithmetic does not see. So:

* memory overrun = the three widened caches (≈ 14.4 GiB over neif's 2.05 GiB); the fast-weight and BITLSTM changes are
  RAM-free;
* the free RAM in neif 2.0 / p2l2x20 is the PPMd pool, ≈ 2 GiB, and giving it up is output-neutral but costs paging
  time (slot 16: weak sign of +0.2–0.4 h per GiB). **Even one widened cache (+4.1 GiB) does not fit**; one extra cache
  at the release geometry (+2.05 GiB) just fits (section 4).
* EG2's system time (12,486 s) is **not** evidence of paging: EG1, which ran at the clamp with a normal pool, also
  shows 12,423 s on the same host (`docs/EX-GIRLFRIEND-1.0.md:90-94`).

### Why ≈ 95 h

EG2 gives no stock-neif-2.0 time on its host. EG1 measured stock neif 1.0 there at 188,499 s against 175,392 s on the
reference machine (×1.075; landscape §3.3). Scaled the same way, neif 2.0 would take ≈ 52.9 h there, ≈ 55.5 h without
PGO (inference), so EG2's changes cost ≈ 39 h (±5 h for the shared host) on that machine. Section 4 splits it.

## 3. Do the changes touch the transformer or the container?

No. The transformer's weights and engine arithmetic are unchanged (`model_opt.cpp` changes: the run-time count of
fast-weight blocks, a `memcpy` of layer 12's mixer input for the extra key, timers; `EX-GIRLFRIEND.md:23-36`). The
fast-weight head learns online on the MLP codes, the caches key on activations, BITLSTM keeps its frozen weights.
They read **whatever transformer is loaded**, so they run on p2l2x20 without retraining and without conflict with our
container. Two weaker couplings (inference): (i) the BITLSTM weights were trained by neif with the 1,024-bit reset on
neif's transformer; p2l2x20 already uses them unchanged, and EG2's no-reset gain was measured with them, so #5 should
carry over (and section 4 shows its gain is mostly in the metadata block, where the transformer is gated off anyway);
(ii) EG2's constants were tuned on neif's states; p2l2x20's weights are a re-trained version of the same network, which
should not move a search-geometry optimum much.

Interaction with the transformer gain: see section 5 ("Stacking"). In short, p2l2x20 is a container gain bought with a
slightly worse payload, the EG2 levers correct transformer errors, and the cross term is estimated at ≤ 10 KB. We take
the two as additive with a −10 % haircut on the EG2 part for sub-additivity (EG2's own #1+#2 screen: −10,675 vs −10,896
sum, 98 %).

## 4. Timing on our nodes (job 18452227)

**Setup.** EG2's own research build (`PORT_ENTRY 0`, `PORT_CMX_MEAS 1`: release coding unless an environment knob is
set; no PGO, as EG2 ships), built with our pinned toolchain by `harness/slurm/l1build.sbatch` (jobs 18452126 /
18452127; sources `$HP_WORK/wt/37b-eg2/{meas,geomS}`, the second with only kFlip 15, kPre 512, kDedupLog 10 changed in
`semantic_cache.h`). Six arms in one job on one node (node223, EPYC 9534), one pinned core each, `comp9.unpacked -e`,
logging `CMX` lines every 250,000 coder bytes. A watcher inside the job (`$HP_WORK/wt/37b-eg2/stop_at.sh`) attached
`perf stat -p` to each coder at stream byte 15,000,000 and stopped it at 18,000,000, so the instruction counts cover the
same 3 MB of stream in every arm (the end of the text-start articles and the redirect block, transformer live
throughout). Scripts: `$HP_WORK/wt/37b-eg2/run37b.sbatch`; results `$HP_RUNS/37b-eg2/<arm>/`
(`perf_window.csv`, `perf_stat.csv`, `stderr.log`, `rss.txt`, `time.txt`). Cost: 12 cores × 1.82 h + builds 2.5 ≈
**24 core-h**.

| arm | knob | Δ bytes 0–13.0 MB (metadata) | Δ bytes 15–18 MB | Δ user instructions 15–18 MB | peak tree RSS |
|---|---|---:|---:|---:|---:|
| ctl | release | 0 | 0 | 0 (1.2640e13) | 10,272,564 kB |
| fw8 | `CMX_FW_BLOCKS=8` (blocks 8–15) | 0 | −91 | **+1.17 %** | 10,276,756 kB |
| fw12 | `CMX_FW_BLOCKS=4` (EG2's 4–15) | 0 | −156 | **+2.66 %** | 10,273,424 kB |
| sk12 | `CMX_SEMKEYS=12` (one extra cache, release geometry) | +43 | −94 | **+1.29 %** | 10,276,388 kB |
| geomS | kFlip 15, kPre 512 (search only, no RAM) | 0 | −131 | **+1.19 %** | 10,275,312 kB |
| bitl0 | `BITL_SEQ=0` | **−761** | −10 | 0.00 % | 10,274,044 kB |

Cycles were recorded too but are unusable: `bitl0` executes the same instructions as `ctl` and shows −20 % cycles
(core-to-core noise on a busy node, as slot 02 found). Instruction counts are exact.

**Readings.**
1. **The BITLSTM change is a metadata-block effect.** 761 of EG2's 1,218 B on 50 MB come from the first 13 MB (the
   16-cell metadata weight set); the text gains ≈ 3–12 B per MB. Full stream ≈ **−2 to −8 KB**, not tens of KB. Free.
2. **Fast weights cost about twice what EG2 estimated.** Four more blocks add 1.17 % instructions, eight add 2.66 %.
   Slot 02 measured the shipped 4-block head at 3.0 h with perf sampling (6.1 % of cycles for a much smaller share of
   instructions: memory-bound). Calibrated on that, **fw8 ≈ +2–3 h, fw12 ≈ +4.5–6.8 h** on the reference machine; the
   floor, at the program's average cycles per instruction, is +0.6 / +1.3 h. EG2's "about 3 h" for fw12 is at that floor.
   Bytes: −30 / −52 B per MB of this window, ≈ −15 / −25 KB full stream if uniform (EG2's 50 MB: −28 / −33 KB).
3. **One extra cache at the release geometry fits under the clamp**: RSS unchanged (+3.8 MB at 18 MB of stream), so
   the PPMd pool had ≥ 2.05 GiB to give. Its compute is +1.29 % instructions, i.e. about one more SEMCACHE: **+0.6 to
   +2.5 h** (floor at average CPI; top at a release-SEMCACHE cost of 1.4 h measured in slot 02 grown for fill). The PPMd
   pool then sits near its 64 MiB floor for the whole run; at 18 MB the PPMd model is still small, so this run cannot see
   that paging cost (system time 107 s vs 132 s for ctl). Slot 16 saw +0.2–0.4 h per GiB taken from the pool (weak):
   **+0.4 to +0.8 h, unmeasured, and possibly worse because it removes the pool entirely.**
4. **The search-only widening (16 probes, re-rank 512) costs about one release SEMCACHE**: +1.19 %, **+0.6 to +2.3 h**,
   no RAM. Slot 06's semdeep (6 probes, re-rank 256) was +0.78 %, +0.49 h.
5. Bytes in this window are early-cache numbers (the index is still filling) and only rank the arms.

**Split of EG2's ≈ +39 h on its host (inference).** Per instance at EG2's full geometry the bucket scan reads
16 × 63 = 1,008 slots per table instead of 16 × 15 (×4.2 over geomS), so a widened instance costs ≈ 4–5 release
SEMCACHEs ≈ 6–12 h; three instances ≈ 20–36 h. Plus fast weights on 12 blocks +4.5–6.8 h, no PGO ≈ +2.5 h (slot 15:
the profile is worth ≈ 5 %), and PPMd paging with a 64 MiB pool (unknown). Sum ≈ 27–45 h against ≈ 39 h observed.
**Time overrun: mostly the three widened caches (≈ 2/3), then the fast-weight extension (≈ 1/6), then no-PGO and
paging. Memory overrun: entirely the caches.** BITLSTM costs neither.

## 5. What fits on top of p2l2x20, and its value

**Headroom of p2l2x20.** Run time: 55.19 h compress on our nodes vs 59.93 h for neif 2.0 on the same node type (−4.74 h,
−7.9 %). Scaled to the reference machine by neif's own ratio (49.18 / 59.93 = 0.821): ≈ **45.3 h compress, ≈ 45.4 h
decompress** (decompress scaled from neif's 61.70 h ours / 49.3 h theirs; computed, decompression of p2l2x20 still
running) against a limit of 54.52 h at T = 1,284 (53.6 h at T = 1,306): **≈ 8–9 h of headroom**. Keeping at least neif's
own margin is the operational rule we already use: stay under the baseline's 59.9 h on our nodes, i.e. spend ≤ 4.7 h of
our-node time (≈ 3.9 reference hours); spending up to ≈ 5.5 reference hours still leaves ≥ 3 h margin. RAM: p2l2x20 is at
the same clamp (9.79 GiB); the only spendable RAM is the PPMd pool (≥ 2.05 GiB, measured in section 4), paid in paging
time.

| candidate | RAM | time (ref. h) | ΔS full stream (band) | KB/h | fits? |
|---|---|---|---|---:|---|
| #5 BITLSTM no reset | 0 | 0 | −2 … −8 KB | ∞ | yes |
| #1a search only (kFlip 15, kPre 512, kDedupLog 10) | 0 | +0.6 … +2.3 (≈ 1.0) | −30 … −90 KB (≈ −50) | ≈ 50 | yes |
| #2 layer-12 cache, release geometry | +2.05 GiB (whole PPMd pool) | +1.0 … +3.3 (≈ 1.8, incl. paging) | −60 … −150 KB (≈ −100) | ≈ 55 | yes, if late-stream paging is mild (unmeasured) |
| #4 fast weights on 8 blocks | ≈ 3 MB | +2 … +3 | −15 … −30 KB | ≈ 9 | time only, poor rate |
| #4 fast weights on 12 blocks | ≈ 6 MB | +4.5 … +6.8 | −25 … −40 KB | ≈ 6 | no (eats the margin) |
| #1b 63 entries/bucket | +2.97 GiB per instance | large (scan ×4.2) | part of #1 | | **no** (RAM) |
| #1c ring 2^25, history 2^26 | +1.1 GiB | small | −6 … −8 KB (slot 16) | | no (RAM better spent on #2) |
| #3 release-key cache, other seed | +2.05 … 6.16 GiB | ≈ +1.5 h | −10 … −30 KB | | **no** (RAM) |

Byte bands are from section 2 with our own corrections (BITLSTM from section 4; #1a as the search half of #1, bracketed
by slot 06's semdeep −26 KB at about a third of the probes and EG2's #1 band); **none is isolated at full length by anyone**.

**In-limit subset = #5 + #1a + #2**: ≈ +2.8 reference hours (band +1.6 … +5.6), +2.05 GiB from the PPMd pool,
**≈ −150 KB gross (band −90 … −250)**. After a −10 % haircut for sub-additivity and transfer, and +2 … +6 KB of program for
a lean port (one parametrised SEMCACHE instead of EG2's generated copies, two mixer inputs, the end stage), **≈ −135 KB
net (band −80 … −220 KB)**. Caveat on the price of time: each lever returns ≈ 50–55 KB per hour, below the 85 KB/h
that `board/attempts.tsv` charges for run time (2.8 h × 85 = 238 KB), so under that convention the bundle is a net
loss of ≈ 100 KB. It pays only because p2l2x20's ≈ 8–9 h of headroom has no other buyer today; if a transformer arm
appears that needs those hours at > 55 KB/h, it should get them first.

**Stacking with p2l2x20.** p2l2x20 is a transformer + container change (container −261,527 B per copy, payload
+386,087 B: its transformer is ≈ 0.45 % worse on the payload, slot 24 / L3 run 18403024). EG2's levers do not touch
the transformer or the container (section 3), so the two stack without retraining. The cross term: the caches and fast
weights correct transformer errors, and p2l2x20 makes slightly more of them, so if anything they gain a little more on
p2l2x20; the 0.765 pass-through bounds the other direction (a CPU change that absorbs transformer error takes ≤ 23.5 %
of a transformer change, and p2l2x20's payload change is small). Inference: |cross term| ≤ 10 KB.

**Combined estimate: S ≈ 93,251,989 − 135 KB ≈ 93.12 MB (band 93.03 … 93.17 MB)**, i.e. −0.27 MB vs neif 2.0
(−0.21 … −0.36 MB), **0.57 … 0.72 MB short of the award line 92,455,066**. Run time ≈ 48 h reference (≤ 51 h worst case),
RAM at the clamp.

## 6. cmix-neif 3.1

* **What**: `github.com/OleksandrDreval/cmix-neif-3.1`, 9 commits by **Oleksandr Dreval** on top of the unchanged neif
  2.0 source (35d1957), last 6ca2864 on 2026-11-14 (`N31 README.md:3-10`). GPL-3.0-only. Eight "zero-retraining"
  iterations (`CHANGES.md`).
* **Claimed S**: `comp9` 2,833,100 B, "**projected** `S = comp9 + archive9`" **90,969,263** (−2,419,693)
  (`README.md:52`, `:64`). No 3.1 `archive9` exists in the repository: the projection takes neif 2.0's S, subtracts the
  container saving in both files and assumes the payload does not change. Claimed peak RSS "~3.34 GiB" (`README.md:53`).
* **Submitted?** No evidence. The repository claims no submission; the LTCB page (fetched 2026-11-24, whole HTML
  grepped) has no cmix-neif 3.1 or Dreval row (EG2 2.0 is there, row 124); our `docs/community.md` has nothing. The
  prize page could not be fetched (expired certificate).
* **Diff vs neif 2.0** (56 files, +5,085 / −4,600; our earlier reading in `docs/notes/03-weights-stream-anatomy.md`
  §2.1 and `board/log.md` 2026-11-18):
  1. `qat-snap`: a data-free, lossy re-quantisation of the 2.0 weights onto {0, ±2, ±4, ±7} with rate-distortion
     heuristics and 4-bit-mantissa scales; container 3,744,629 → 2,535,202 B. **We measured it**: 47.5 % of int4
     weights changed; on the full evaluator 2.29 vs 1.28 bits/token (+1.01, ≈ +55 MB of payload); on our CPU row screen
     1.386 → 2.489. Its only accuracy check is a 73 KB raw-XML benchmark that passes on the fast-weight head. Of the
     −1.21 MB per copy, ≈ 40 KB is the new container coder and ≈ 1.17 MB the lossy change (`board/log.md:60-71`,
     `:136-160`, `:286-298`).
  2. Container coder (sign/magnitude trees, split-Dirichlet, Lehmer re-permutation): ≈ −40 KB per copy on the snapped
     weights; only represents the 7-value grid. On *our* QAT weights the size term already empties the odd levels
     (slot 04/23), so the coder idea is not obviously transferable; our own lossless-recoding ceiling is ≈ 10.7 KB
     static, 67 KB oracle (slot 03).
  3. BITLSTM: slot-1 weights rounded to 3 mantissa bits and packed one byte each (49,158 → 24,669 B of `.rodata`;
     lossy, cost not measured), dead training fields removed, an AVX2 "bit-exact" active-cell path (speed, not
     measured).
  4. Memory: `DYN_KLEMME_KIB` lowered to **3.5 GiB**, PPMd pool capped at **1 GiB**, SEMCACHE mapped
     `MAP_NORESERVE`, a 69 MiB `word_label` leak fixed, ≈ 161 MiB less pre/post-processor heap, 792 KiB less
     `ModelleId` (`CHANGES.md:12`). The "3.34 GiB" is a lowered clamp plus demand paging, not freed memory: SEMCACHE's
     ring is full by ≈ 9 % of the stream (slot 06) and becomes resident; a 1 GiB pool means more PPMd paging, i.e. time.
     No full-run RSS or time is recorded for 3.1 (inference from the absence of any run log).
  5. Packer build RAM 9.12 → 1.51 GiB (build only), stub start order, kernel deduplication (`decomp_bin` −17 B).
* **Useful for us?** Not the weights or the container. Possibly the two output-neutral memory fixes (69 MiB
  `word_label` leak, `Predictor::FreeFxcmRest()`; ≈ 70 MiB during coding) as a small RAM credit if we add a cache, after
  checking they are real in 2.0 and bit-exact. Worth ≤ a few hundred MiB of RAM, 0 bytes of S by themselves.

## 7. Already tried here (no repeats)

| EG2 lever | closest thing we already measured | outcome there | repeat? |
|---|---|---|---|
| #1 geometry: probes + re-rank | slot 06 `semdeep` (6 probes/table, re-rank 256) | −26 KB projected, +0.49 h (52 KB/h) | EG2 goes 4× further (16 probes, 512); new point on the same curve |
| #1 geometry: entries per bucket | slot 16 `idx2` (30/bucket, +960 MiB) | −31…−37 KB, +0.36 h instr. + paging; "dead at the margin" | EG2's 63/bucket costs 3 GiB more; does not fit |
| #1 geometry: ring | slot 16 `ring2` (2^25) | −6…−8 KB for +1.09 GiB | same lever; poor |
| #2/#3 extra SEMCACHE instances | none (slot 14 ran a kNN on another key *as a transformer input*, negative) | — | **new** |
| #4 fast weights on more blocks | slot 02: FW head 3.0 h, removal +0.47–0.65 MB; slot 07: test-time training ≤ 15 KB/h, FW head captures ≈ 75 % of `udelta` | — | **new** (block count never varied) |
| #5 no BITLSTM state reset | slot 06 BITLSTM online learning (negative); slot 11 larger offline heads (negative) | — | **new** (state reset never varied) |
| EG1 levers (E1, E3b, FW head, W3 tables) | in neif 2.0 already (E1, E3b, FW head) or measured flat (W3 ≈ 6 KB/GiB, landscape §7.3) | — | no |

## 8. Recommendation

Port, in this order, as compile-time switches on our p2l2x20 tree (`exp/` branch from the p2l2x20 release build), and
measure with the L1 harness before any full run:

1. **#5 BITLSTM no reset** (6 lines, `bit_head.cpp:973-985`): −2 … −8 KB, free. Too small to justify a run of its own;
   bundle it.
2. **#2 layer-12 SEMCACHE at release geometry** (+2.05 GiB from the PPMd pool): the largest in-limit item, −60 … −150 KB
   for ≈ +1.8 h. **The one unknown that can kill it is PPMd paging once the pool is gone**; the first measurement is an
   L1 run to ≥ 30 % of the stream (the PPMd model and SEMCACHE ring are both full well before that), reading system time,
   instructions and bytes per window against `02-report/stream_rate.tsv` (no control needed). If paging is bad, try the
   cache at kNLog 23 (1.5 GiB) to leave the pool ≈ 0.5 GiB.
3. **#1a search-only widening** (kFlip 15, kPre 512, kDedupLog 10; no RAM): −30 … −90 KB for ≈ +1 h, same L1 run as
   a second arm. Applies to both instances if #2 is in.
4. Skip the fast-weight extension (≈ 6–9 KB/h), the third cache and 63-entry buckets (RAM), and the ring growth.

Expected value of the bundle: **≈ −135 KB (band −80 … −220 KB) on top of p2l2x20, ≈ +2.8 reference hours, RAM at the
clamp**; S ≈ 93.12 MB. Cost to find out: ≈ 2 builds + one 2-arm L1 run to 30 % (≈ 80 core-h: two runs of ≈ 20 h at 2 cores each
for the memory), then one L3 compress + decompress (≈ 2 × 60 h). It does not change the strategic picture: even the top of the
band leaves us ≈ 0.57 MB short of the award; it is worth doing because it is cheap, independent of the transformer line,
and stacks with whatever that line produces, provided no transformer arm needs the same hours at more than ≈ 55 KB/h
(section 5). Two practical cautions: EG2's numbers come from a build without PGO, and a
port changes the profiled functions (`SemPredBit`, `SemByteStart`, the bucket scan, `bit_head` step), which then compile
without profile (slot 15: the profile is worth ≈ 5 % in all); and our decompression of p2l2x20 must finish before its
time is taken as the base.

Nothing from cmix-neif 3.1 is worth porting for S. Its 69 MiB `word_label` leak fix may be worth checking as a small RAM
credit for #2.

## 9. Housekeeping

* No full runs, no GPU. CPU ≈ 24 core-h on `berzelius-2026-259` (builds 18452126/127, arms 18452227).
* EG2 was read through a detached worktree of `origin/HEAD` in the scratchpad (removed afterwards); the local branch of
  `U/ex-girlfriend` is unchanged at e923fae.
* No row in `board/attempts.tsv`: nothing here is a measured or extrapolated S of a build of ours.
