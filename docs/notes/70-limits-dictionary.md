# Slot 70 (fresh explorer): limits accounting (dead by reading) and growing the word dictionary (dead by exact count)

Slot file `board/slots/70-limits-accounting.md`; log entries 2026-11-25T20:05Z, 20:30Z, 20:55Z in `board/log.md`.
Branch `exp/70-dict-grow` (worktree `$HP_WORK/wt/70`), code `harness/explore70/`, evidence `$HP_WORK/runs/70/`.
Compute: one CPU job (18483063, 2 cores, ~10 min). GPU: none.

The lead asked this round's explorers to question load-bearing numbers directly. Both families here do that; both died
at their first, pre-registered test.

## Family A: how much run time and RAM the committee really allows (questions "≈ 5 h unused")
**Doubt.** The 49.2 h might be a Berzelius timing scaled by a guessed Geekbench ratio, and a workload bound by L3
bandwidth (int4 GEMV) and DRAM latency (hashed context models) need not scale like Geekbench 5. If the real headroom
were 10–15 h, every "freed hours have no buyer" result would turn into free hours. "10 GB" might also mean 10^9 B,
which would put the leader's 9.77 GiB (10.49·10^9 B) over the limit.

**Reading (no job).**
* The 49.18 h / 49.3 h are the leader's own Judging Assistant runs on GCP c2d-highcpu-8 (EPYC 7B13, Zen 3), T = 1,284,
  limit 54.52 h (docs/landscape.md §3.1, docs/community.md B.1). T on that machine type spans 1,284–1,306 (±0.9 h).
* On fast desktops the headroom is smaller, not larger: neif 1.0 used 96 % of the limit on a 5950X (39.35 h of 41.01 h
  at T = 1,707), against 90–93 % on c2d.
* The Judging Assistant's formal RAM limit is 10 GiB = 10,737,418,240 B of peak RSS, and 9.75 GiB entries are being
  accepted (community.md B.3).
* Slot 45 M6 had already shown with instruction counts that our ±8 % node-to-node time spread is noise.

**Verdict.** Headroom is 4.4–6.2 h at best. Kill line met.

## Family I: grow the word dictionary for the transformer (questions the CM-era 54,857 words)
**Doubt.** `english.dic` comes from the context-mixing lineage and is rebuilt by `dict_derive.cpp` from hints that
reproduce it. It was never re-optimised next to a transformer. Slot 55 measured only the shrink direction: spelled
letters cost 5–6 % more bits than the codes of the same 7.5-letter words, at every model size above the smallest.
Slot 11 had listed the opposite direction, growing the dictionary, as "unknown". Spelled letters are 11.5 % of bytes
and 13.7 % of bits.

**Measurement (exact, job 18483063).** `spelled_runs.py` maps the 208-symbol rows of
`pkg/neif2-full/pkg/ppmd-bytes.uint8` (488,038,367 rows) back to raw bytes. It finds maximal `a–z` runs and splits them
into suffixes (the byte before the run is a code byte, from the ≥ 7-letter prefix rule) and standalone spelled words,
then counts the standalone runs by type.
* Spelled letters: 51.67 M (10.6 % of rows). 2.17 M of them are suffixes. 11.17 M standalone runs, 1,026,602 types.
* Upper bound for adding the best K types:
  U(K) = Σ (s × 1.52 bits/letter × letters × occurrences) − 22 bits per dictionary-article entry.
  The 1.52 bits/letter is the class mean (slot 11), which is generous for these frequent candidates. 22 bits per entry
  compares with today's article at ≈ 17.5 bits/word.

| candidates | s = 6 % (slot 55's measured gap) | s = 10 % (generous) |
|---|---:|---:|
| all runs (the pre-registered statistic) | – | 424 KB (K ≈ 54 k) |
| words ≥ 4 letters | 98 KB (K ≈ 29 k, count ≥ 22) | 234 KB |
| words ≥ 5 letters | 84 KB | 203 KB |
| ≥ 4 letters, inside today's free 3-byte code space (10,503 codes) | 76 KB | 146 KB |

The all-runs figure passes 0.3 MB only through 1–3-letter runs: interwiki/language codes and name particles (de 180 k,
tr, em, uk, fr), single letters and roman numerals. A 3-byte code makes those *longer* in rows, and slot 55's per-word
gap does not apply to them. Even moving "de" to a 1-byte code is worth ≈ 3 KB. The frequent words that are missing are
names, foreign words and URL fragments (jewishencyclopedia, uchicago, findarticles, kreis, luzon, daimyo) at ≤ ~600
occurrences each. Every frequent English word is already in the dictionary.

**Verdict.** The realistic ceiling is ≈ 0.1 MB, and ≤ 0.23 MB even at s = 10 %, before any retraining. Killed. The
row saving (≈ 2.4–3 M words × 4–6 rows ≈ 12–15 M rows, 2.5–3 %, ≈ 0.7 h) does not change this.

## Other families on my list (all below the bar on facts read after claiming)
* B. Per-component price of the CPU stack (questions "85–150 KB/h" as uniform). Slot 02's ledger and slot 68's F3 put
  every component at ≥ 69 KB/h, while the best zero-byte buyer pays ≤ 40 KB/h. No swap gains.
* C. CPU text models on the raw-text view. The coder codes transformed bytes, so a raw-view model's word distribution
  would have to be mapped onto code-byte bits. The dictionary transform was built to help context mixing. ≤ 0.27 MB
  even if the CPU stack improved by 10 %.
* D. A zero-byte second neural model trained online. The leader removed the online byte LSTM (−2.2 to −4.8 h) and the
  BITLSTM backward pass as not worth their hours. Dead.
* E. Program bytes outside the container. 184 KB in `archive9`, 210 KB in `comp9`. Slot 11: ≤ 16 KB available.
* F/G/H. Phrase codes, row-level gating of fxcm, an AVX-512 judge: all of them only free or save hours, and hours sell
  at ≤ 40–50 KB/h with 5.3 h already spare.
* Census stubs (looked at while choosing, decoded with `harness/explore70/decode.py`): what is left of the 36 k census
  pages is the title, placeholder marks and human-written text at 1.01 bits/byte. No template residue to remove.

## What I would try next
Nothing in these two families. The two levers that are still measurably large are the transformer's training (main
line, slot 68's r_train) and buyers for the ≈ 7 h that batching (slot 08) and separator folding (slot 22) could free
at near-zero bit cost. That second lever is worth ≈ 0.3 MB only if buyers at ≥ 40 KB/h exist for all 12 h
(5.3 h spare plus 7 h freed). Today's measured buyers (EG2 port, SEMCACHE widening) total only a few hours at that rate.
