# Slot 11, round 2: program bytes (C), per-window coder settings (D), offline calibration of transformer rows

Requested by the lead after the canonical-token family closed (`docs/notes/11-canonical-tokens.md`).

## C. Program bytes (exact) — negative: <= 3 KB reachable, <= 16 KB even at -Os everywhere

**What the program bytes are** (`harness/explore11/progsize.py`, cut header at file offset 120 of comp9):
comp9 = packed program 211,438 B (stub 7,919 + full stream 203,519 for the 619,918 B image) + hints 45,782 + order
40,703 + container 3,744,629 + 12. The decompressor written into archive9 is stub + the stream cut after the first
Nd = 538,880 image bytes: 7,919 + 175,966 = 183,885 B. **Programs in S: 211,438 + 183,885 = 395,323 B** (matches
the landscape budget). Image: .text 455,323, .encoder_only 81,038, .rodata 72,768 (of which bit_head::kBlobW, the
BITLSTM weights, 49,158 B; other named tables 12 KB; ~11.6 KB unnamed literals), dynamic-linking metadata ~6 KB.

**Packer vs strongest general CM** (the exact packer input, recreated byte-identical, 619,918 B; jobs 18374208,
18374429; paq8px upstream HEAD c84f576 built from source):

| coder | decompressor part (538,880 B) | whole image (619,918 B) |
|---|---:|---:|
| xz -9e | 271,056 | 314,912 |
| xz --x86 + lzma2 9e | 264,700 | 306,036 |
| paq8px -9 | 181,453 | 208,902 |
| paq8px -12L (LSTM) | 179,265 | 206,173 |
| **entry's packer (stream only)** | **175,966** | **203,519** |

The entry's packer beats paq8px -12L by 1.8 % / 1.3 % with a 7.9 KB stub; a better packer is not a lever.

**Compiler flags, exact packed bytes** (full recipe incl. PGO, two-link function order, pack; jobs 18374236-40,
builds `$HP_WORK/builds/11-c-*`; branch `exp/11-progsize`):

| build | .text | image | comp9 program | decompressor | programs in S | Δ S |
|---|---:|---:|---:|---:|---:|---:|
| base (sha256 976bf2d3… = published) | 455,323 | 619,918 | 211,438 | 183,885 | 395,323 | 0 |
| fast group -O2 (bbbdae8) | 447,744 | 612,334 | 209,979 | 182,404 | 392,383 | **-2,940** |
| fast group -Os (f86a2d5) | 436,461 | 599,422 | 206,697 | 179,154 | 385,851 | -9,472 |
| every group -Os, incl. transformer kernels (a00625b) | 396,437 | 559,342 | 203,245 | 175,703 | 378,948 | -16,375 |
| minsize forced on 359 profile-cold functions | 453,200 | 617,854 | 211,529 | 183,984 | 395,513 | +190 |

The fast group (context models, mixers, coder) is where the 12.9 h of text-model time goes; -Os there would cost
hours (at 85 KB/h, any slowdown above ~7 min loses). -O2 is the only candidate, worth 2.9 KB if it neither slows
the coder nor changes coded bytes (fast-math group, so unverified). Forcing minsize on cold functions shrinks the
image by 2 KB but packs 99 B worse per copy (the packer likes the -O3 code shape). The leader already compiles its
cold groups with -Oz, cuts the encoder-only code out of the decompressor and orders functions for the packer.
Remaining small item: the BITLSTM weights (bf16, ~22.7 KB packed per copy); int8 would save perhaps 10-15 KB of S
but changes coding (needs an L1 run).

## D. Choosing the better coder setting per window, sent as side info — negative: <= ~16 KB

No new run needed: 19 existing 10 % L1 runs code the identical stream with different settings (ablations of
BITLSTM, fast weights, fxcm, SEMCACHE, template abstain; tau, SEMCACHE quantiles, online BITLSTM rates, ...), and each
`l1_progress.tsv` gives the coder's output bytes every 50,107 stream bytes. Oracle = per window the cheapest
setting; side info charged at log2(N) bits per window (`harness/explore11/oracle_windows.py`,
`runs/11/d/oracle_windows.txt`). Control 8,305,426 B at 49,605,930 stream bytes.

| window | oracle over all 19 settings | side info | net vs control | best single setting (bitl2000), whole prefix |
|---|---:|---:|---:|---:|
| 50 KB (991 windows) | -3,762 | 526 | -3,235 | -2,173 |
| 1 MB (50 windows) | -3,024 | 26 | -2,997 | -2,173 |
| 5 MB (10 windows) | -2,838 | 5 | -2,832 | -2,173 |

Per-window choice adds only ~1.1-1.6 KB beyond the best global setting on 10 % of the stream: about 11-16 KB on the
whole file (extrapolated, and optimistic: it ignores that a switched run's model state differs from each setting's
own history). The settings, even drastic ablations, rank the same way in nearly every window.

## E. Offline calibration table for transformer rows (fresh-list pick) — negative: the rows are calibrated

Idea: fit offline, per context class, a temperature T and a PPMd exponent a, p' ~ p_tf^(1/T) * p_ppmd^a over the
grammar-allowed values, and ship the table (a few hundred bytes). Classes: grammar mask (43) x top-probability
bucket (8) x position in the document (4). Tool `harness/explore11/row_calib.cpp` (engine replay, as row_mask_ce),
grid T in 0.70..1.50 (15 values) x a in -0.15..0.20 (7); `calib_fit.py` fits on one sample of 300 C40 documents and
evaluates on the two others (job **18374458**, 4.40 M scored rows; `runs/11/calib_fit_300.txt`).

| | result (bits/token, transformer alone, grammar-masked base 1.368-1.386) |
|---|---|
| best single global (T, a) | **T = 1.00, a = 0.00** in all three samples (the identity) |
| per-class table, fitted on another sample (classes >= 200 / >= 1000 rows) | **+0.00016..+0.00032 / +0.00005..+0.00016 (worse)** |
| oracle: table fitted on the evaluation sample itself | -0.00061..-0.00070 (~40 KB, in-sample only) |

The shipped transformer is calibrated per class to within what a table can learn; out of sample a table only adds
noise. Family closed without an L1 run (the mixer would pass on less than the transformer-alone number anyway).

## Where this leaves slot 11
Four families measured negative in this session (exact next-byte constraints, program bytes, per-window settings,
calibration), each below ~16 KB of S. Remaining items on my list: offline-trained larger final-stage networks
(item 2, needs BITLSTM training + L1, borders on 06), BITLSTM int8 weights (<= 10-15 KB), dictionary
re-optimisation and distillation (both need GPU retraining).
