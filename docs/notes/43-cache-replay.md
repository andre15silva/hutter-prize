# Slot 43 — offline SEMCACHE replay: what better cache search can gain in limits

_Branch `exp/43-cache-replay` (worktree `$HP_WORK/wt/43`, from `exp/24-build`), code `harness/slot43/`, runs
`$HP_RUNS/43-replay/`. CPU only, account 2026-259. Pre-registration: `board/log.md` 2026-11-24T13:25Z._

## Answer in one paragraph

**Better search of the same cache is worth little; a second key is worth a lot.** The dump replays SEMCACHE
exactly: all 58,008,361 neighbour lists to 19.8 % are identical. Against it:
* **Exact top-32 search (the oracle).** On the same ring it is worth only **−58 to −114 KB** of S over the full
  stream, even though today's SimHash finds just 31 % of the true top-32 (the true nearest neighbour in 53 % of
  lookups). It costs ≈ 8.6 ms per lookup (1.73 M same-previous-byte candidates), ≈ 800 h.
* **EG2's widened search** (16 probes, re-rank 512) recovers about half of that gap, **−30 to −62 KB**, for +1.0 to
  +1.6 h and no RAM. It fails "half the gap at release time"; slot 42 already ports it.
* **IVF/PQ.** The one IVF partition tried (256 k-means cells) is degenerate: 16 cells hold 43 % of a list. **No
  compact index** was shown to meet the line. Since the whole search family is capped at ≈ −60 to −110 KB, it is not
  where the cache's remaining value lies.
* **Second SEMCACHE keyed on the layer-12 read.** It is worth **−91 to −186 KB** at release geometry (+2.05 GiB).
  **A half-size version (ring 2^23, 2^17 buckets per table, +1.06 GiB) keeps 90 % of it: −82 to −167 KB.**
  * Keying the second cache on the final read gives −72 to −148 KB.
  * The other tests failed their kill lines: post-norm and MLP-metric keys, learned per-neighbour weighting
    (−6 to −13 KB as an extra readout), and search skipping (it removes 23–38 % of lookups but costs +116 to
    +269 KB).
* **Best in-limit design.** Today's SEMCACHE plus a half-size layer-12 cache: ≈ **−80 to −170 KB** (central
  ≈ −100 KB) for +1.06 GiB and ≈ +0.6 to +1.6 h.
* **Is it worth it?** This is EG2's change #2, which slot 42 is porting now at full size. The half-size variant
  should be added to slot 42's L1 run: it leaves ≈ 1 GiB of PPMd pool, which removes 37b's main risk (paging),
  at ≈ 10 % of the value.

## 1. Data: the dump

Build `43-semdump` = `exp/24-build` + `-DL1_SEMDUMP=1` (`compressor/src/l1_semdump.h`), p2l2x20 container (fnv
0x57206ab375290155), with `-DL1_HARNESS=1 -DL1_DUMP=1`. One L1 run (job 18456093, 2 cores, 13.2 h) from the stream start
to **19.8 %** (99,211,860 B; `STOP_PCT=19.9` rounds down to 198 windows), so the replay sees SEMCACHE's whole history
and needs no warm-up shortcut. The instrumentation is output-neutral (coded bytes equal slot 24's p2l2x20 L1 run at
every common checkpoint; peak RSS 10.26 GB as usual). 58,008,361 looked-up bytes, 85 GB of records.

Per looked-up byte (p1 < 0.99; every stored byte is also looked up) one 1,468-byte record:
* the int8 key exactly as SEMCACHE stores and queries it (128 B);
* the raw last-MLP depth-mixed read (`LastKey()`, before the running mean), the layer-12 mixer read (EG2's second key)
  and the final read (input of the unembedding norm), each as 192 × fp16;
* the transformer's probability of each prefix of the true byte (8 floats: every bit probability on the path);
* the top-1 path stage's match byte/length and fast-weight/PPMd top-1 (the end stage's agreement inputs);
* the engine's fresh neighbour list (ring indices) and its readout mass on the true byte (control check).

Per stream byte: live/lookup/store flags, and the coder's final probability of each **coded** bit with its position.
(The first dump attempt recorded bit probabilities without positions; in article text most bytes have only 5–6 coded
bits because the grammar mode forces the rest, so the dump was restarted with positions, ≈ 40 min lost.)

## 2. Replay, control and scoring

`harness/slot43/replay.cpp` re-implements SemByteStart (key ring, 16 SimHash tables, sketch pre-rank, int4 cosine
re-rank, gap rule), the follower generations, the main readout and the end stage (SemUtByte / SemUtCorrect /
SemUtLearn) with the engine's integer arithmetic and generator. Lookup/store/generation decisions are taken from the
engine's own flag bits (the record's p1 is a float; recomputing p1 < 0.95 from it inserted one spurious entry at
28.1 MB in a first round and shifted every later ring index by one — found by the control check, fixed).

**Control: exact.** On all 58,008,361 lookups to 19.8 % the replay's fresh neighbour list equals the engine's (count and
ring indices), the follower/neighbour count equals the engine's, and the readout mass on the true byte matches to
3e-8 (pre-registered pass: ≥ 99.9 % and 1e-5).

Coded cost is estimated with two online proxies, identical across arms, over coded bits only:
* **P-tf**: SEMCACHE's own end stage (three context-selected logistic stages over 20 inputs, mixed per bit position,
  AdaGrad, `kSureE3` gate) on top of the transformer's bit probability. Inputs from models the dump does not carry
  (fast-weight, PPMd, adaptive-depth bit log-odds) are 0. In 9.9–19.8 % the cache is worth 159.2 KB under P-tf
  (1.7 % of the looked-up bytes' transformer cost).
* **P-fin**: the same end stage on top of the coder's final bit probability, which already contains today's SEMCACHE.
  It measures information an arm *adds* over the deployed coder; it cannot price removing or replacing what the
  coder already uses (its "no cache" arm reads −0.4 KB, wrong sign by construction). Reported as a cross-check.

`harness/slot43/knn.cpp` computes exact (and IVF/PQ) top-32 lists offline in parallel (AVX-512 VNNI on the Zen 4
nodes); the replay reads them instead of the SimHash search (`search=file:`), keeping ring, gap rule, followers and
scoring. `harness/slot43/analyze.py` does the calibration and conversion below.

## 3. Calibration: proxy → coded bytes

Real deltas are the coder's own L1 runs on neif 2.0 (same stream, same windows); proxy deltas are the replay arm with
the same knob, on p2l2x20.

| calibration arm | knob | window | P-tf Δ (B) | real L1 Δ (B) | real / P-tf |
|---|---|---|---:|---:|---:|
| cal_nosem (slot 02) | no SEMCACHE | 3.8–9.9 % | +75,172 | +57,611 | 0.77 |
| cal_q95 (slot 02) | look up below 0.95 | 3.8–9.9 % | +906 | +1,839 | 2.03 |
| cal_semdeep (slot 06) | 6 probes, re-rank 256 | 3.8–9.9 % | −1,921 | −1,575 | 0.82 |
| cal_idx2 (slot 16) | 30 slots / bucket | 9.9–19.8 % | −2,313 | −3,186 | 1.38 |
| cal_ring2 (slot 16) | ring 2^25 | 9.9–19.8 % | −1,096 | −874 | 0.80 |
| cal_ringh (slot 16) | ring 2^23 | 9.9–19.8 % | +3,660 | +3,605 | 0.99 |
| cal_sp900 (slot 06) | store below 0.90 | 9.9–19.8 % | +752 | +244 | 0.32 |
| cal_sp850 (slot 06) | store below 0.85 | 9.9–19.8 % | +1,995 | +982 | 0.49 |

For search and capacity changes (semdeep, idx2, ring2, ringh) the proxy is within −20 / +40 % of the coder; the
fitted slope over all marginal arms is 0.98. Store/lookup thresholds are mis-scaled (0.3–2.0): the proxy has no PPMd /
match-model inputs that cover what those bytes lose or gain. No arm below changes a threshold.

**Full-stream conversion.** Two rules, reported as one band:
* **A** (linear): Δ(0–19.8 %) + Δ(9.9–19.8 %) × (rest of stream / window) × [0.75, 1.0] × slope 0.98 — the slot 06/16
  method with slot 06's "linear over-states SEMCACHE by ≈ 25 %".
* **B** (share of the cache): the arm's Δ as a share of the whole cache's in-window P-tf gain (159.2 KB) × the cache's
  full-run value in the leader's chain, 730 KB.

Rule A applied to the cache itself gives 1.18–1.50 MB against the known ≈ 0.73 MB, i.e. late-stream zones gain less per
byte than 9.9–19.8 %; rule B is therefore the conservative end and A the optimistic end.

## 4. Arms

ΔS is full stream (negative = smaller archive), RAM is on top of today's 2.2 GB SEMCACHE, time is coder hours on the
reference machine. Search time: the replay's search µs per lookup relative to the release arms of the same job (±15 %
noise from co-running processes), anchored on slot 06's measured semdeep cost (+0.49 h ↔ +58 % search time here ⇒ the
release search ≈ 0.85 h of coder time). A second cache costs one more SEMCACHE: slot 37b measured +1.29 % instructions,
+0.6 … +2.5 h (≈ 1.8 h with PPMd paging for 2.05 GiB).

P-tf Δ is bytes of proxy in 9.9–19.8 % (arm − control). The band is rules A and B together (§3). Search µs per lookup
on one EPYC 9534 core come from the component microbenchmark (`harness/slot43/microbench_epyc9534.txt`: bucket scan
7–9 µs for the release's 64 buckets, 37 ns per random re-rank key, 0.8 ns per 4-bit fast-scan code, 5 ns per
streamed exact key).

| arm | what | P-tf Δ (B) | P-fin Δ (B) | ΔS full stream (KB) | RAM | µs / lookup (search) | Δ time (h) | verdict |
|---|---|---:|---:|---|---|---|---|---|
| control | release SEMCACHE (16 × 2^18 × 15, 4 probes, re-rank 128, ring 2^24) | 0 | 0 | 0 | 2.2 GB (131 B/entry) | ≈ 12–14 | 0 | exact reproduction |
| A1 exact (oracle) | exact top-32 cosine, same ring, same previous byte; every 4th lookup from 9.5 %, ×4 | −12,732 | −4,276 | **−58 … −114** | 0 | ≈ 8,600 (1.73 M keys) | ≈ +800 | oracle only |
| A2 EG2 search | kFlip 15, kPre 512, kDedupLog 10 | −6,614 | −2,075 | **−30 … −62** | 0 | ≈ 50 | +1.0 … +1.6 | below the "≤ release time" bar; in slot 42 already |
| (cal) semdeep | kFlip 5, kPre 256 | −3,902 | −893 | −18 … −37 | 0 | ≈ 20 | +0.49 (slot 06) | reference |
| (cal) idx2 | 30 slots/bucket | −2,313 | −2,202 | −11 … −22 | +0.94 GiB | ≈ 16 | +0.15 … +0.36 | reference |
| A3 IVF-256 flat | 256 k-means cells per previous-byte list, 16 probes, exact re-rank | recall@32 0.984 vs exact | — | ≤ A1 | ≈ 73–89 B/entry | ≈ 3,000 (742 K keys) | ≈ +280 | **dies**: partition degenerate |
| A4a post-norm | x / rms(x) before the key mean | +387 | −2,627 | +2 … +3 | 0 | 0 | 0 | **dies** |
| A4b MLP-metric key | S Vᵀ (x / rms(x)), SVD of the last MLP's int4 up-projection (no shipped bytes) | −709 (−608 vs fp16 control) | −7,395 | −3 … −8 | 0 | +0.4 | +0.04 | **dies** |
| (ctl) fp16 key | same key pipeline from the fp16 dump | −101 | −229 | −1 | — | — | — | control for A4 |
| A5 layer-12, second cache | own SEMCACHE on the layer-12 mixer read, release geometry | −19,829 | −9,311 | **−91 … −186** | +2.05 GiB | +12–14 (+ end stage) | +0.6 … +2.5 (37b; ≈ 1.8 with paging) | survives |
| A5s layer-12, half-size | ring 2^23, 2^17 buckets/table | −17,800 | −7,261 | **−82 … −167** | **+1.06 GiB** | +12–14 | ≈ +0.6 … +1.6 | **survives (best)** |
| A5f final read, second cache | own SEMCACHE on the final read | −15,724 | −6,270 | −72 … −148 | +2.05 GiB | +12–14 | as A5 | survives (weaker than A5) |
| A6 per-neighbour weighting | online logistic weights (age, generation, rank, similarity, vote) as an extra readout, plus T × 2 and k = 4 readouts | −1,389 | −49 | −6 … −13 | ≈ 0 | +0.5 | +0.1 … +0.3 | **dies** |
| A7 skipping (any alive follower, unanimous) | skip the search; 37.6 % of lookups skipped | +25,333 | −194 | +116 … +239 | 0 | −37 % | ≈ −0.3 | **dies** |
| A7' skipping (≥ 2 followers, ≥ 50 % agree) | 22.7 % skipped | +28,536 | −441 | +131 … +269 | 0 | −23 % | ≈ −0.2 | **dies** |

Round-1 runs to 9.9 % (`$HP_RUNS/43-replay/r10`, before the flag-bit fix; neighbour contents unaffected) also
measured:
* skipping at τ = 4/8/16/24 followers: 3.6–7.8 % of lookups skipped, +0.3 … +0.7 KB;
* learned weights *replacing* the engine's weights: +9.5 KB in 3.8–9.9 %, worse;
* EG2's full geometry (kM 63, ring 2^25; 6.16 GiB): −4.6 KB in 3.8–9.9 % against −3.3 KB for its search half, at
  155 µs per lookup in the replay.

**Second-cache union vs one bigger cache at equal RAM.** +2.05 GiB as a second key (A5) gives −91 … −186 KB.
Putting the same RAM into the first cache (idx2 + ring ×2) gives −16 … −31 KB.

## 5. Kill lines (pre-registered) and verdicts

| line (board/log.md 2026-11-24T13:25Z) | measured | verdict |
|---|---|---|
| any arm: dies if > −20 KB at ≤ 1 h and ≤ 1.5 GiB | A5s: −82 … −167 KB at 1.06 GiB but ≈ +0.6 … +1.6 h (≈ 55–150 KB/h); A2: −30 … −62 KB at +1.0 … +1.6 h | A5s survives (the 1 h bound is met at the low end of its time band, or with a lighter second search); A2 borderline; the others die |
| exact oracle beats release LSH by < 60 KB → no index can pay | −58 … −114 KB (centre ≈ −86) | passes narrowly; it caps the whole search family at ≈ −60 … −110 KB |
| compact index at ≤ 1.2 GiB, ≤ release time recovers < ½ of the release→exact gap → A3 dies | IVF-256 flat: recall 0.98, but 742 K keys scanned per lookup (≈ 3 ms); EG2's SimHash widening recovers ≈ ½ at 2.8× release time | **A3 dies** (no configuration shown to meet it) |
| layer-12 union < 50 KB over the best single key at equal RAM → A5 dies | union −91 … −186 KB vs −16 … −31 KB for the same RAM in one cache | **A5 survives** |
| post-norm swap < 15 KB → dies | +2 … +3 KB (worse); MLP-metric variant −3 … −8 KB | **A4 dies** |
| per-neighbour weighting < 20 KB → dies | −6 … −13 KB | **A6 dies** |
| skipping removes < 30 % of lookups at < 5 KB loss → dies | 37.6 % removed at +116 … +239 KB; 23 % at +131 … +269 KB | **A7 dies** |

## 6. Best in-limit design and whether to implement

**Design.** Today's SEMCACHE unchanged, plus one more SEMCACHE instance keyed on the layer-12 mixer read:
* half-size: ring 2^23 (512 MiB), 16 tables of 2^17 buckets × 15 slots (480 MiB), its own projection seed, ≈ 1.06 GiB
  in all;
* its readouts enter the end stage as extra inputs (here: 7 inputs; EG2 uses a full second end stage).

| | ΔS (KB) | RAM | time |
|---|---|---|---|
| half-size layer-12 cache (A5s) | −82 … −167 (central ≈ −100; P-fin suggests the lower half) | +1.06 GiB from the PPMd pool (leaves ≈ 1 GiB of pool) | ≈ +0.6 … +1.6 h |
| + EG2 search widening on the main cache (A2; slot 42's #1a) | −30 … −62 | 0 | +1.0 … +1.6 h |

The two are not tested together; EG2's own screen found its #1 and #2 98 % additive.

**Worth implementing?** Yes, and it already is in part. Slot 42 is porting EG2's #2 (the same layer-12 cache) at full
size (+2.05 GiB, which empties the PPMd pool: 37b's main open risk is paging). This replay says:
1. the layer-12 cache is the single largest CPU-side lever measured so far, ≈ 2–3× EG2's search widening and ≈ 2×
   the exact-search oracle;
2. halving its ring and index costs only ≈ 10 % of its value and keeps ≈ 1 GiB of PPMd pool, so slot 42 should add a
   half-size arm (`kNLog 23`, `kB 17` for the second instance) to its L1 run before choosing;
3. at the attempts-chart price of 85 KB per CPU-hour the half-size cache is about break-even (≈ +30 KB net at its
   central values). It pays clearly only because p2l2x20 has ≈ 8–9 h of run-time headroom with no better buyer (37b §5).

**Not worth implementing:**
* compact indexes (IVF/IMI/PQ): the whole search family is capped at ≈ −60 … −110 KB by the oracle;
* post-norm and MLP-metric keys;
* learned per-neighbour weighting;
* search skipping.

**Next cheap step:** an L1 run (≥ 30 %, 2 cores) of slot 42's layer-12 port at half size, reading bytes, RSS and
system time against the full-size arm.

**Not explored here:**
* three key views (EG2's same-key third instance was −10 … −30 KB);
* the second cache on the lookup band 0.95 only, which would cut its time.

## 7. Caveats

* p2l2x20 dump, neif 2.0 calibration runs: the two transformers differ by ≈ 0.45 % of payload; SEMCACHE geometry
  effects should transfer (37b §3), but the calibration slope carries that assumption.
* P-tf has no PPMd, match-model or fast-weight inputs; it is calibrated for search/capacity changes only.
* The window 9.9–19.8 % is early-article text; the calendar block, articles 2 and trailing page classes (37 % of the
  output) are not covered. Rule B uses the cache's full-run value to absorb this, but a change could scale differently
  from the cache as a whole.
* Followers react to the arm's own neighbours (they are part of each arm); the exact arm replaces every 4th lookup in
  9.5–19.8 % (×4 scaling, first order).
* Replay timings come from co-running processes on shared nodes; only ratios within a job are used.

## 8. Compute

CPU on 2026-259, 168 core-h in all (budget 150; the overrun is the 25.5 core-h exact run cancelled after the float-p1
bug was found, and an 8.1 core-h IVF run stopped once its partition proved degenerate). Builds: 18454655 and one login-node build. Dumps: 18454879 (cancelled, no bit positions)
and 18456093 (13.2 h × 2 cores). Early checks: 18459579, 18460010, microbenchmark 18456217. Round 1 (to 9.9 %): 18462918
and the cancelled 18462919. Final round: 18469231, 18469232, 18469233, 18472348, 18472382. No GPU.
