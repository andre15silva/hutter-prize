# Hutter Prize landscape: cmix-neif 2.0 and its lineage

Compiled 2026-11-18 from the cloned upstream repositories only. Nothing was built or run; every number
comes from a file that was read, and the file is cited. Paths are relative to

`U = /proj/assert-berzelius/users/x_andaf/hutter-prize-work/upstream`

Conventions: "N2" = `U/cmix-neif-2.0/README.md`, "N2T" = `U/cmix-neif-2.0/training/README.md`,
"N1" = `U/cmix-neif-1.0/README.md`, "N1T" = `U/cmix-neif-1.0/training/README.md`,
"BH" = `U/cmix-neif-beehive/README.md`, "BHT" = `U/cmix-neif-beehive/training/README.md` (section 12),
"EG" = `U/ex-girlfriend/README.md`, "EGA" = `U/ex-girlfriend/docs/ABLATIONS.md`,
"CV" = `U/cmix-views/README.md`, "WF" = `U/cmix-wolf-2/README.md`, "FX" = `U/fx2-cmix-T/writeup.md`.
KB/MB are used as the authors use them (decimal). **"(computed)" marks arithmetic done here from cited
numbers; "(inference)" marks a judgement of this document, not a statement of any upstream file.**

## 0. Things that contradict the brief or each other (read first)

1. **cmix-wolf-p14's "34.8 h" is not a like-for-like speed-up over the ~51 h of beehive.** The 34.8 h
   (also written "33,8 h" encode, 34.77 h decode) was measured on the author's desktop, "local Ryzen 7900,
   24 cores" (`U/cmix-wolf-2/environment.txt`), whose Geekbench T is not stated. Beehive's 52.14 h / 50.96 h
   are on an AWS EPYC 7R13 with T = 1292 (BH section 2). Beehive itself ran in 32:40:23 (encode,
   `U/cmix-neif-beehive/training/beehive/records/full_file/v6_armA_full_encode.log`) and 35:39:12 (decode on
   an EPYC 9755, BH section 2) on faster hosts. For the reference machine WF gives only a *projection* of
   42.1 h, with no method, next to the sentence that P14 "is within a few percent of Beehive's". The only
   same-input speed evidence is "9.5% faster" on a 16 MB fixture (WF, "Evidence"). Details in section 3.4.
2. **P14's README mis-describes two of its levers.** WF calls E1 "interpolated mixer-error feedback" and
   E3b "timestamp-window progress features into the mixer". The source says otherwise:
   `U/cmix-wolf-2/src/b1_interp.h` and `src/ts_progress.h` are byte-identical to the files of the same name
   in `U/ex-girlfriend/src/` (checked with `diff`), and `src/neif_levers.h` describes E1 as the revision-id
   interpolation residual and E3b as the 9-record timestamp slope, i.e. ex-girlfriend's metadata levers.
   Neither `README.md`, `CHANGES.md` nor `NOTICE.md` of cmix-wolf-2 mentions ex-girlfriend or Ryan Landay.
3. **Transformer time share is inconsistent across the docs.** N1 section 3.1 says "about 44 % of the run
   time with an earlier, smaller model of 12 layers ... not measured for this model"; N2 section 3.1 says
   the beehive architecture costs "+9 % instructions per transformer row ... about +1.3 h (computed)", which
   implies about 14.4 h (roughly 30 % of 49 h) for the 1.0 model on that stream (computed). No file gives a
   measured breakdown of the 49 h.
4. **Training-loss numbers are not comparable across entries**: 1.0/beehive are evaluated on 547,585,942
   scored positions of the 552.75 MB stream (BHT 12.0), 2.0 on 487,298,491 positions of the 501.06 MB stream
   (N2T 5.3); the stream forms differ.

## 1. Anatomy of cmix-neif 2.0

Result: `archive9` 89,346,392 B + `comp9` 4,042,564 B + args 0 B = **S 93,388,956 B**; 49.18 h compress,
49.3 h decompress at T = 1,284 (limit 54.52 h) on Google Cloud `c2d-highcpu-8` (EPYC 7B13, Zen 3); peak RSS
9.77 GiB (N2 "Result"). AVX2+FMA required, one code path, one thread (N2 1.1).

### 1.1 Pipeline, enwik9 to archive

| stage | what happens | source |
|---|---|---|
| article reorder | fx2-cmix embedding order as modified in 1.0: redirect pages first, calendar pages as one block, five end classes sorted by descending page id, `Wikipedia:` pages before disambiguation pages; shipped as rule + residual (40,694 B) in the compressor only; decompressor sorts by page id | N1 4.5, N2 4.6, N2T 8 |
| page form | XML markup dropped; a page is title line, body, comment line, `minor` line, separator (-17.5 MB of stream in 1.0) | N1 4.9 |
| metadata block | page id (delta), revision id, timestamp, contributor in a head block; part A in stream order, part B sorted by revision id; in 2.0 revision ids < 17,000,000 coded as residual against interpolation over page id, timestamp forecast from slope of last records, contributor names moved to the text; 3.74 MB of stream (1.0: 5.16 MB) | N1 4.9, N2 4.7 |
| census metadata block | 36,148 machine-written US-place pages split into template choice + values; values coded against an online ridge-regression estimate and the mean of the 8 nearest places; 9,280,775 B of stream; pages keep stubs (21.7 MB vs 79.1 MB in 1.0) | N2 4.2 |
| text start | three pseudo-articles behind the blocks: dictionary (0.49 MB), contributor names (1.69 MB), census template texts (0.08 MB) | N2 4.4, `U/cmix-neif-2.0/doc/stream_layout.svg` |
| reversible text rules | a/an rule (44 exceptions), title-repeat marks, derivable link text marks (-4,880,702 B), ISBN-10 check digit dropped (-34,737 B), repeated edit comments as an index (about -1.6 MB) | N2 3.4, 4.4 |
| dictionary transform | word-replacing dictionary, 54,857 entries, 520,804 B, derived at run time from enwik9 + a hint package (47,166 B); partial-word codes only as prefixes from 7 letters | N1 3.2, N2 3.4, N2T 8 |
| **coder stream** | **501,062,281 B over 208 byte values** (1.0: 552,750,198 B), 243,425 pages | N2 4.6 |
| prediction per bit | PPMd -> transformer (+ fast-weight head) -> context-model bank -> layer-0 mixers -> final mixer + SSE -> BITLSTM -> floor stage -> SEMCACHE end stage -> second end stage -> arithmetic coder | N2 3.x, 4.1, 4.5 |
| packing | two-stage context-mixing self-extractor for x86-64; weights container, hints and order residual appended as blocks | N2 4.9 |

### 1.2 Stream zones (N2 `doc/stream_layout.svg`, `doc/stream_rate.svg`, N2 4.6)

Order: metadata block (3.74 MB) | census metadata block (9.28 MB) | text start (2.26 MB) | redirect block
(71,148 pages, 3.65 MB) | articles (72,079 pages, 275.3 MB) | calendar block (3,417 pages, 10.1 MB) | articles
(37,522 pages, 158.9 MB) | census pages (36,519 pages, 21.7 MB) | image pages (13,908 pages, 2.69 MB) |
`Wikipedia:` pages (907 pages, 9.15 MB) | disambiguation pages (7,925 pages, 4.30 MB) | about 6 KB XML head/end.

Zone-dependent behaviour:

* Both metadata blocks: transformer and SEMCACHE off, PPMd at order 14, BITLSTM weight set 1 (16 cells),
  own zone for the adaptive-depth stage and the mixers (N2 4.2). PPMd restarts empty at the end of each
  block; mixer learning-rate schedules restart (stream_layout.svg).
* Text up to the calendar block (page 143,227 of the order): BITLSTM weight set 2; rest: weight set 3
  (N2 4.5).

### 1.3 The transformer (exact form)

| property | value | source |
|---|---|---|
| layers / d_model | 16 / 192 | N2 3.1, N2T 5.1 |
| layer pattern | `[KDA, KDA, KDA, windowed attention] x 4`: 12 Kimi-Delta-Attention linear-attention layers (state covers the whole document), 4 softmax-attention layers | N1 4.1, N2T 5.1 |
| attention window | 2,048 positions in every attention layer (beehive: 1,536; fx2-cmix-T: 1,024) | N2T 5.1, BH 3.1, FX |
| heads | 3 query heads of 64; **one** key/value head shared by all query heads (`n_key_value_heads: 1`) in the attention layers. KDA: 3 heads x 64, convolution size 4 in the upstream recipe (`U/fx2-cmix-T/training_recipes/train_6m.py`); not restated for 2.0 | N1 4.1, N2T 5.1 |
| MLP | width 1024, ReLU-squared (beehive change from 768) | N2 3.1, FX |
| residual form | attention residuals, replace mode, block 2: each sublayer reads a learned softmax mixture of earlier sublayer outputs; `skip_connections: false`, `token_embedding_connections: false` | N2T 5.1 |
| value embeddings | on layers 3, 7, 11, 15 | N2T 5.1 |
| output head | adds the logits of the PPMd prior (`prior_logit_mixing: true`); logit soft cap 15 tanh(l/15) | N2T 5.1, EG |
| alphabet | 208 byte values (frozen); embedding rows 208..215 (digit-run sentinels of 1.0) zeroed in 2.0; two extra tokens for the copy/end marks of computed-value blocks | N2 4.4, 4.6, N2T 5.2 |
| inputs per row | token; PPMd distribution of the next byte (float16 x 208); the two preceding fed tokens; match channel (match model's predicted byte + length class `min(len/8, 15)`). Inserted rows get a fixed order-0 prior (`src/tf1/tf1_prior0_set_v14.h`) except the last row of a block | N2 4.3, N1 4.2, N1T 4, N2T 4 |
| fed-but-not-coded rows | page rows (page number, page id, contributor, date), redirect row, synonyms, link context (<= 256 tokens), aliases, contributor row, heading reminders (1.0); census context/value rows, text-start head lines, computed values (2.0). Digit-run class rows of 1.0 are removed. 55,966,882 inserted rows on 487,865,904 stream rows | N1 4.2, N2 3.1, 4.2, 4.4, N2T 3 |
| parameters | 9,285,596 in training (9,325,119 with quantizers); 1.0: about 7.8 M; fx2-cmix-T: about 6 M | N2T 5.1, N1 3.1, FX |
| weight precision | int4 rows in the range -7..7; Fisher allocation over 39,355 rows: 0.25 % of rows 2-bit, none 3-bit, rest 4-bit; activations int8; unquantized tensors rounded to bfloat16 | N2 4.3, N2T 5.3, FX |
| container | format NP2, **3,744,629 B**, appended to both executables. 3.23 bits per parameter (computed: 3,744,629 x 8 / 9,285,596) | N2 "Result", N2T 6 |
| documents | one per article; a run of redirect pages plus the following page is one document; each text-start article is a document; pieces cut at 2^17 fed rows (RoPE table) | N1 3.1, N1T 4, N2 4.4 |
| gate | first 13,023,920 positions (both metadata blocks, with 6-byte header) withheld in training and coding; title line of page 0 is a short gated run | N2T 2, `U/cmix-neif-2.0/training/tf/1_dump/README.md` |
| skipped work | rows whose output nobody reads compute only K and V of the last layer and skip the head (1.0); such rows are computed in blocks of up to 16 (2.0, -0.49 h computed) | N1 3.4, N2 3.1 |
| fast-weight head | second distribution from online-learned matrices on the codes of MLP blocks 12..15 (from ex-girlfriend) | N2 3.1, `U/ex-girlfriend/docs/FAST_WEIGHTS.md` |

### 1.4 Other predictors

* **PPMd**: order limit per context between 8 and 25 from the classes of the last two bytes; order 14 in
  the metadata blocks; working area 14,000 MiB in a sparse file `ppm.page`, paged by the program through a
  pool of 4 KiB frames that starts at 1 GiB and grows to at most 4 GiB with a 256 MiB margin under 10 GiB;
  warmed up with dictionary codes and word stems (N1 4.8, N2 4.8, 4.4). Its distribution is also the
  transformer's prior input.
* **Context-model bank**: the cmix/fxcm_v26 text model (`src/models/fxcmv1.cpp`), match models (second
  match channel, indel recovery), word-label model (log-bilinear over 16 words), exclusion model over
  page/revision ids, grammar automaton (marks structurally fixed bits: about 9 % of bit decisions in 1.0,
  about 89 M more bits in 2.0) (N1 3.3, 3.4, N2 3.6). fx2-cmix prints "num models 461"
  (`U/fx2-cmix/README.md`); the count for 2.0 is not stated.
* **Mixers**: layer-0 input width about 590 (N1 3.4); 24 layer-0 mixers in 1.0 (N1 3.3), one of which
  selects its row by transformer confidence in eight steps in 2.0 (N2 3.6; the mixer count of 2.0 is not
  stated); final mixer with 24 extra rows by transformer state/confidence, a
  Bayesian four-expert term (transformer, fast-weight head, PPMd, text model; fixed share 0.01) and SSE
  mixing at 0.4..0.6 (N2 3.6). Adaptive depth: a 33-weight logistic model skips the cascade where
  |logit| > 7 (8 in 1.0, where it skipped 39 % of bits) (N1 3.4, N2 3.6).
* **BITLSTM**: additive logit correction behind mixer+SSE; three frozen weight sets (16, 32, 32 cells),
  24,579 bfloat16 weights = 49,158 B compiled in, no backward pass; inputs: 21 mixer-row columns, 12
  transformer inputs, 4 SEMCACHE inputs, raw mixer output, shape features, previous bit, bit-position
  one-hot, 32-value projection of the transformer state (N2 4.5).
* **SEMCACHE**: kNN memory over last-layer MLP-input states (192 values -> 128-value key at 4 bits = 64 B).
  Ring of 2^24 entries (1 GiB keys), 16 SimHash tables of 2^18 buckets x 15 entries (960 MiB), about 2.2 GB
  in all, taken from the PPMd pool. Looks up where the transformer's top probability is < 0.99, stores
  where < 0.95; 4 buckets per table, best 128 by sketch, 32 neighbours by cosine at least 1,024 bytes back,
  temperature 0.02; neighbours of the last four lookups are followed for up to 24 bytes. Output feeds the
  mixers, BITLSTM and an online-trained end stage (three logistic models over 20 features + a combiner);
  a second 16-feature end stage follows (N2 4.1).
* **Arithmetic coder**: `src/coder/`; a floor stage with a 32-bit probability sits behind BITLSTM (N2 3.6,
  section 7 file list).
* **Packer**: stage 1 a small context mixer over byte masks (Crinkler/oneKpaq form); stage 2 an x86-64
  context-mixing decoder driven by an instruction-length decoder, with run/byte-history slots, indirect
  contexts and a jump-target model; unpack 52 s / 45 s per start, 1.5 GiB peak (N2 4.9).

## 2. Byte budget of S = 93,388,956 B

All rows from N2 "Result" and N2 4.9 (packer tables) unless noted; shares computed.

| item | bytes | share of S | note |
|---|---:|---:|---|
| transformer container x 2 | 7,489,258 | 8.02 % | 3,744,629 B in `comp9` and in `archive9` |
| coded payload | 85,417,870 | 91.46 % | header of `U/cmix-neif-2.0/doc/stream_rate.tsv` ("coded output 85417870 B") |
| packed program, compressor | 188,741 | 0.20 % | includes 81,038 B (unpacked) of encoder-only code |
| packed program, decompressor | 161,189 | 0.17 % | |
| BITLSTM weights, packed, x 2 | 45,393 | 0.05 % | 22,697 + 22,696 (49,158 B raw each) |
| dictionary hints + order residual + header | 86,497 | 0.09 % | computed: 3,831,126 fixed blocks - 3,744,629; counted once |
| size field | 8 | | N2 1.2 |
| **sum** | **93,388,956** | | reproduces S exactly (computed) |

Check: `archive9` = 183,885 (decompressor) + 3,744,629 + 85,417,870 + 8 = 89,346,392 (computed).
The dictionary is no longer a separate archive block; it travels as the first article of the stream (N2 3.9).
Unpacked image 619,918 B; packing saves 844,513 B of S vs none, 232,381 B vs UPX (N2 4.9).

### Payload by zone

`doc/stream_rate.tsv` has 1,001 rows of `from_byte, to_byte, output_bytes, bits_per_stream_byte` in windows of
0.1 % of the stream; **it carries no zone labels**. Zone sizes and mean rates are printed in
`doc/stream_layout.svg` and `doc/stream_rate.svg`; bytes below are size x rate / 8 (computed), and an
aggregation of the TSV windows by those boundaries (computed here with awk, boundaries good to one 0.5 MB
window) agrees and sums to 85,417,870.

| zone | stream MB | bits/byte (stated) | payload MB (computed) | TSV aggregation MB | share of payload |
|---|---:|---:|---:|---:|---:|
| metadata block | 3.74 | 2.39 | 1.12 | 1.07 | 1.3 % |
| census metadata block | 9.28 | 1.20 | 1.39 | 1.45 | 1.7 % |
| text start (dictionary article 0.49 MB at 1.96) | 2.26 | 1.25 | 0.35 | 0.32 | 0.4 % |
| redirect block | 3.65 | 0.86 | 0.39 | 0.44 | 0.5 % |
| articles before the calendar block | 275.3 | 1.48 | 50.93 | 51.01 | 59.7 % |
| calendar block | 10.1 | 0.74 | 0.93 | 0.92 | 1.1 % |
| articles after the calendar block | 158.9 | 1.28 | 25.42 | 25.41 | 29.8 % |
| census pages | 21.7 | 1.01 | 2.74 | 2.78 | 3.3 % |
| image pages | 2.69 | 0.54 | 0.18 | 0.16 | 0.2 % |
| `Wikipedia:` pages | 9.15 | 1.08 | 1.24 | 1.23 | 1.4 % |
| disambiguation pages | 4.30 | 1.14 | 0.61 | 0.63 | 0.7 % |
| whole stream | 501.06 | 1.364 | | 85.42 | |

Ordinary article text is about 89.5 % of the payload, about 82 % of S (computed). Everything that is
metadata or census (two blocks + census pages) is about 5.3 MB, 5.6 % of S (computed).

For 1.0 (N1 4.5, `U/cmix-neif-1.0/doc/stream_rate.tsv` header): stream 552,750,198 B, coded output
87,897,431 B, mean 1.27 bits/byte; metadata part A 2.85, part B 1.74, redirect block 0.90, articles 1.52 /
1.31, calendar 0.74, census pages 0.43 (79.1 MB), image 0.53, `Wikipedia:` 1.07, disambiguation 1.14
(`U/cmix-neif-1.0/doc/stream_rate.svg`). Rates are not comparable zone by zone across versions (N2 4.6).

BITLSTM trace replay gives another split of the text payload: bits seen by BITLSTM cost 51,937,483 B in
"text 1" and 31,204,098 B in "text 2" before BITLSTM, 51,613,625 B and 30,992,072 B after
(`U/cmix-neif-2.0/training/bitl/record/replay_text1.txt`, `replay_text2.txt`).

## 3. Time budget

### 3.1 Measured totals

| entry | compress / decompress | machine, T (Geekbench 5 single core) | limit 70,000/T | source |
|---|---|---|---|---|
| fx2-cmix | about 65 h (decompress) | Xeon 3.10 GHz Cascade Lake, T = 1026 | 68.2 h | `U/fx2-cmix/README.md` |
| cmix-lex | 51.5 h / 54.5 h wall (43.56 h CPU) | i7-8700, T = 1200 | 58.33 h | `U/cmix-lex/README.md` |
| fx2-cmix-T | not stated ("do not break the ... runtime limit") | not stated | | FX |
| cmix-neif 1.0 | 48.72 h / 48.73 h (run 1); 49.58 h (run 2); 39.35 h | c2d EPYC 7B13 T = 1,306; same type T = 1,289; Ryzen 9 5950X T = 1,707 | 53.60 / 54.31 / 41.01 h | N1 1.2 |
| ex-girlfriend | 61.13 h / 67.12 h | Threadripper 3970X, shared host; T not stated | not stated | EG |
| beehive | 52.14 h / 50.96 h; also 32:40:23 encode and 35:39:12 decode on faster hosts | EPYC 7R13 T = 1292; EPYC 9755 (T not stated) | 54.18 h | BH 2, encode log |
| cmix-wolf P14 | 34.8 h ("33,8 h" in the same file) / 34.77 h | "local Ryzen 7900"; T not stated; projection 42.1 h at T = 1292 | 54.18 h (reference) | WF, `U/cmix-wolf-2/environment.txt` |
| cmix-views | 58.3 h / 54.8 h, **14.0 GiB RSS** | Ryzen 9 9950X3D under WSL2; T not stated | not stated | CV, `U/cmix-views/VERIFICATION.md` |
| cmix-neif 2.0 | 49.18 h / 49.3 h | c2d EPYC 7B13, T = 1,284, Judging Assistant | 54.52 h | N2 1.2 |

Headroom of 2.0 on its test machine: 5.3 h, 9.8 % (computed). T on that machine type was measured between
1,284 and 1,306 (N1 1.2, N2 1.2), which moves the limit by about 0.9 h (computed).

### 3.2 Where the time goes in 2.0

No file gives a measured component breakdown of the 49 h, and no absolute instruction counts are given,
only percentages and computed hours. N2 3.8: "The figures are computed from instruction or cycle counts or
from the stream length and do not add up."

| component / change | time | basis | source |
|---|---|---|---|
| SEMCACHE | +4.5 to +5.5 h (already includes -2.3 h from vector kernels, exact reciprocal division, prefetch) | estimate from cycles per lookup on Zen 2 and lookup counts on an earlier stream | N2 3.2, 3.8 |
| beehive transformer at window 2048 vs 1.0 model | +9 % instructions per transformer row, about +1.3 h | computed | N2 3.1 |
| fast-weight head | +1.0 to +2.2 h | computed | N2 3.1 |
| rows in blocks of 16 / online-softmax depth mixture | -0.49 h / -0.26 h | computed from instruction counts | N2 3.1 |
| census template form (stream 47 MB shorter) | -4.4 h | computed from stream length | N2 3.3 |
| small byte LSTM (80 cells) removed | -7 % instructions, -2.2 to -4.8 h | instruction/cycle counts on Zen 2, 8 MB | N2 3.6 |
| BITLSTM without backward pass (vs 32 cells online) | -1.3 % instructions, -0.4 to -1.6 h | 2 MB of page text on Zen 2 | N2 3.5 |
| adaptive-depth threshold 8 -> 7 | -0.75 % instructions | | N2 3.6 |
| link-context index | -1.6 % instructions, -60 MB RAM | | N2 3.4 |
| transformer-confidence mixer context | +0.06 h | computed | N2 3.6 |
| unpacking | 52 s (`comp9`, three starts) / 45 s (`archive9`) | Zen 2 | N2 1.8, 4.9 |

Inherited from 1.0 (N1 3.1, 3.4): BITLSTM (16 cells, online from 20 %) about +3 to +4 % of run time;
adaptive depth -5.1 % instructions; mixer bank -6 %; small logit table -4.5 % wall; branch-free context-map
states -2 % wall; prefetch -2.4 %; huge pages -1.7 %; build constants -3 % instructions; PGO -2.7 %; integer
attention kernel -5.9 % instructions; frozen alphabet -4 % instructions; about eight kernel/layout items
-6 % instructions; page form -17.5 MB of stream = -1.1 h. One percent of progress takes between 0.23 and
0.86 h (N1 1.4).

Derived, **inference**: (a) time per MB of stream is 0.063 h (1.0: 1.1 h / 17.5 MB) to 0.094 h (2.0: 4.4 h /
47 MB); 0.094 x 501 = 47 h, so run time is roughly proportional to stream length. (b) If +9 % = +1.3 h, the
1.0-size transformer costs about 14.4 h on this stream and the 2.0 transformer about 15.7 h, about 17 to
18 h with the fast-weight head; with SEMCACHE about 5 h, the context-model bank, PPMd, mixers and BITLSTM
would take the remaining roughly 25 h. This conflicts with the "44 %" of N1 (section 0, item 3) and is
unverified.

Engine reference point (fx2-cmix-T's 12-layer, window-1024, 6 M model on an EPYC 7702 at 3.337 GHz):
516,127 cycles/token = 6,464 tokens/s; int4 x int8 matmuls 49.7 %, windowed attention 29.3 %, KDA 17.4 %,
rest 3.6 %; 60.6 % of a derived theoretical maximum; L3 hot set about 7.2 MB
(`U/fx2-cmix-T/cpp_infer/REPORT.md`). Beehive: "dense weights (~6 MB per token) stream from L3" (BH 3.4).

### 3.3 How each derivative changed speed

| entry | change | effect | source |
|---|---|---|---|
| beehive | window 2048 -> 1536 | time effect not stated; strict cross-entropy 1.26970 at 2048 vs 1.27404 at 1536 | `.../beehive/records/SHA256_ARTEFACTS.txt` |
| beehive | shared-KV fused attention kernel | "about 3 % faster for the whole compressor", bit-identical | BH 3.2 |
| beehive | dense-kernel prefetch 2 KB -> 6 KB | -4.1 to -6.3 % engine time on EPYC 7R13; 8 KB similar, 12 KB slower | BH 3.4 |
| beehive | byte LSTM off | not isolated | BH 3.3 |
| beehive overall | | 52.14 h at T = 1292 vs 1.0's 49.58 h at T = 1,289 | BH 2, N1 1.2 |
| ex-girlfriend | one-block fast-weight head | +12.87 % wall on a 160 MB screen (shared host) | EG, EGA |
| ex-girlfriend | E1 revision-id residual | -4.62 % wall on a 12 MB metadata-heavy fixture (stream 159,000 B shorter) | EG, EGA |
| ex-girlfriend overall | no PGO in the build, bigger tables | 220,072 s vs reproduced stock neif 188,499 s on the same shared host | EGA |
| cmix-views | extra views, recurrent word history, FW head, bigger tables | 58.3 h, 14.0 GiB; not isolated | CV |
| cmix-neif 2.0 | section 3.2 | 49.18 h at T = 1,284 vs 1.0 49.58 h at T = 1,289 | N2, N1 |

### 3.4 cmix-wolf P14 specifically

What P14 changes against beehive (`U/cmix-wolf-2/src/port_cfg.h`, `src/neif_levers.h`, WF, `CHANGES.md`):
PRL per-row mixer step decay (`PORT_PRL 1`); E1 and E3b (ex-girlfriend's metadata levers, see section 0);
IND, the two double-indirect models that 1.0 removed, restored (`PORT_RESTORE_IND 1`, layer-0 row +2
columns); kGate 0.35, stated to be inert. Transformer, weights, prefetch constant, PGO profile and
preprocessing are beehive's, unchanged. Fast weights and bigger tables are off (`PORT_FW 0`, `PORT_BIGTAB 0`).

None of these is a speed optimisation; IND adds work. The documents contain no explanation of a speed-up.
What they contain: "P14 graft ... 9.5% faster" on the fixture of the first 16 MB of the preprocessed stream
(WF); full-stream times on a desktop with unstated T; a projection of 42.1 h at T = 1292 with no method.
**Inference**: the fixture begins with the metadata block, where E1 shortens the stream and ex-girlfriend
measured -4.62 % wall, so the fixture figure likely overstates any full-stream effect; and the 34.8 h is
explained by the faster host, as beehive's own 32.7 h / 35.65 h on fast hosts show. A measured P14 time on
a T-rated machine does not exist in the repository.

## 4. Measured gains

"Isolated" = the technique was toggled alone against a control. Negative = smaller/faster. "at N %" = a
full run read at that share of the stream. The neif READMEs warn that rows are sub-additive and do not sum
to the release difference (N1 section 3, N2 section 3).

### 4.1 Release-level (bundled, full runs)

| entry | S (B) | against | delta S | time | source |
|---|---:|---|---:|---|---|
| fx2-cmix | 110,793,128 | | | 65 h, T 1026 | `U/fx2-cmix/README.md` |
| cmix-lex | 109,650,047 | fx2-cmix | -1,143,081 | 51.5 h, T 1200 | `U/cmix-lex/README.md` |
| fx2-cmix-T | 100,424,672 | cmix-lex | "8.43 % improvement" | not stated | FX, N2 "Result" |
| cmix-neif 1.0 | 95,914,051 | fx2-cmix-T | -4,510,621 (4.49 %) | 48.72 h, T 1306 | N1 "Result" |
| ex-girlfriend 1.0 | archive 91,778,237, comp9 3,995,122 (S not stated; 95,773,359 + args, computed) | neif 1.0 archive | -135,106 archive | 61.13 h, T n/s | EG |
| beehive | 94,705,591 | neif 1.0 | -1,208,460 (1.26 %) | 52.14 h, T 1292 | BH 1 |
| cmix-wolf P14 | 94,677,221 | beehive | -28,370 | see 3.4 | WF |
| cmix-views 1.0 | archive 90,515,901, comp9 3,946,605 | beehive archive | -247,891 archive | 58.3 h, 14.0 GiB | CV, VERIFICATION.md |
| cmix-neif 2.0 | 93,388,956 | neif 1.0 / beehive | -2,525,095 (2.63 %) / -1,316,635 (1.39 %) | 49.18 h, T 1284 | N2 "Result" |
| ex-girlfriend 2.0 | 93,040,255 | neif 2.0 | -348,701 (0.37 %) | 94.61 h, 24.29 GiB, T n/s | section 4.3 |
| cmix-neif 3.1 | "projected" 90,969,263 (no archive) | neif 2.0 | claimed -2,419,693; its weights +1.01 bits/token (measured here) | not run | section 4.3 |

### 4.2 Technique rows

| technique | entry | effect on S or payload | time / RAM | how measured | isolated? | source |
|---|---|---|---|---|---|---|
| pre-trained transformer in place of online LSTM | fx2-cmix-T | quantized loss 0.911 nats/byte vs LSTM 1.23 | LSTM was "about half of the wallclock" | training loss; S only as release | no (plus 3 bug fixes) | FX |
| 75 % KDA layers | fx2-cmix-T | lower loss than 20/33/50/80/100 %; no number | faster inference | small-scale training loss | yes, loss only | FX |
| int4 weights + int8 activations | fx2-cmix-T | loss +2.6 % vs bfloat16 | enables int8 kernels | training loss | yes, loss only | FX |
| container v2 (RoPE recomputed, adaptive int4 coding) | fx2-cmix-T | 39,615,533 -> 2,930,652 B; adaptive int4 coding -63,347 B (3.786 vs 3.907 bits/weight) | none | file sizes | yes | `U/fx2-cmix-T/cpp_infer/COMPRESSION.md` |
| transformer vs online LSTM | neif 1.0 | about -6 MB archive with a first smaller model; container 3,716,667 x 2 against that | largest time item | full runs, early model | partly | N1 3.1 |
| attention window | neif 1.0 | vs 1024 at 39 %: 2048 -48.6 KB, 2560 -61.4 KB; 3072 10.1 KB behind 2560 at 34 % | 2560 +5.5 % instructions, 3072 +10.4 % (12-layer model) | five models, full runs read at 7/34/39 % | yes | N1 4.1 |
| prompt rows in front of the title (ablation by bug) | neif 1.0 | +167 KB at 20 %, extrapolated 0.8 to 0.9 MB, when a model trained with them loses them | | one buggy run stopped at 20 % | reliance, not gain | N1 4.2 |
| bfloat16 rounding + counting container | neif 1.0 | -115,514 B per container | none | file size; no rate cost on 20 MB | yes | N1 3.1 |
| dead neurons removed / container v4 | neif 1.0 | -10,961 B / -10,301 B per container | none | file size, archive identical | yes | N1 3.1 |
| BITLSTM (16 cells, offline on 20 %, then online) | neif 1.0 | about -0.3 MB archive vs none (estimate at 32 %); -44 KB archive / -32 KB S vs untrained online 32-cell | +3 to +4 % | full runs (pair differs in 5 other settings) | mostly | N1 3.1 |
| small byte LSTM 80 cells | neif 1.0 | removing it +12 KB at 30 % | +8 % for 64 cells, about +1 h per 16 cells | full run at 30 % | partly | N1 3.1 |
| second match channel | neif 1.0 | -26 KB | neutral | full run | yes | N1 3.3 |
| direct-state-map widths | neif 1.0 | -39 KB | +367 MiB | full run | yes | N1 3.3 |
| mixer learning rates | neif 1.0 | -33 KB (0.75 level), -46 KB (last step 0.1) | none | full runs, earlier model | yes | N1 3.3 |
| compact context-map buckets | neif 1.0 | +10 to 13 KB; recency protection alone -52 KB | -2 GiB RAM | full runs | yes | N1 3.3 |
| PPMd order limit per context | neif 1.0 | -20 KB vs flat order 14 | model 13 % smaller | full run without transformer | yes | N1 3.3 |
| dictionary (larger, reordered) | neif 1.0 | -106 KB S, then -19 KB payload / +54 KB side data | stream -2.0 MB | before the transformer | yes | N1 3.2 |
| order as rule + residual | neif 1.0 | about -100 KB S | none | earlier measurement | yes | N1 3.2 |
| redirect pages in front | neif 1.0 | **+90 KB** S on its own | none | full run, earlier model | yes (kept for prompts) | N1 3.2 |
| metadata block split/sort; timestamp forecast | neif 1.0 | -62 KB; -45 KB on the block | -0.3 h | block coded alone | yes | N1 3.2 |
| page form without XML | neif 1.0 | within noise | -17.5 MB stream, -1.1 h | 80 MB | yes | N1 3.2 |
| adaptive depth | neif 1.0 | +2.7 KB on 80 MB (about +18 KB whole stream) | -5.1 % instructions | 80 MB window | yes | N1 3.4 |
| own self-extracting stub | neif 1.0 | -101 KB S vs earlier stub | 10 s per start | package form | yes | N1 3.6 |
| beehive transformer + recipe + 3 CM settings | beehive | -1,208,460 B S; container 3,649,198 vs 3,716,667; strict CE 1.27404 vs 1.2915 bits/token | 52.14 h | full run | no (bundle) | BH 1, 3.1 |
| size term on all 64 QAT epochs vs last 21 | beehive | container -725,709 B, CE 1.27404 vs 1.26051; S proxy 94,679,539 vs 95,270,207 (-590,668) | none | training CE + container size, S by proxy | yes (proxy) | BHT 12.4, `.../records/armA_finish/matched_finish_packet.json` |
| window 1536 vs 2048 at export | beehive | CE +0.00434 bits/token | not stated | strict eval | yes, loss only | `.../records/SHA256_ARTEFACTS.txt` |
| one-block fast-weight head | ex-girlfriend | -9,047 B payload on a "160 MB" (about 100 MB of stream) prefix; -46,079 B archive in a full encode (decode interrupted) | +12.87 % wall | prefix + one full encode | yes | EG, EGA |
| four blocks instead of one | ex-girlfriend | -5,434 B more on the prefix | not isolated | prefix encode | yes | EGA |
| larger text tables (W3) | ex-girlfriend | -5,496 B on the prefix | RSS 6,026 -> 9,735 MiB at 12 MB | prefix encode | yes | EGA |
| E1 revision-id residual / E3b timestamp slope | ex-girlfriend | -20,782 B / -2,040 B more on a 12 MB fixture | -4.62 % / +0.24 s | 12 MB fixture | yes | EGA |
| four CM levers (PRL, E1, E3b, IND) | wolf P14 | -23,939 B on the 16 MB fixture; -28,704 B archive, +334 B comp9 | "9.5% faster" on the fixture | fixture + full run | no (bundle) | WF, `U/cmix-wolf-2/CHANGES.md` |
| views, word-history RNN, cubic interactions + ex-girlfriend levers | cmix-views | -247,891 B archive | 58.3 h, 14.0 GiB | full run | no (bundle) | CV |
| SEMCACHE | neif 2.0 | **-730 KB S (0.77 %)**; coded output -743,637 B; code +13.6 KB S | +4.5 to 5.5 h, 2.2 GB | pair of full runs (both with online BITLSTM) | yes | N2 3.2, 4.1 |
| beehive architecture in 2.0 | neif 2.0 | "never measured" on its own | +1.3 h | | no | N2 4.3 |
| fast-weight head | neif 2.0 | -71 KB S, code +4.9 KB | +1.0 to 2.2 h | pair of full runs with the 1.0 transformer | yes | N2 3.1 |
| container entropy coding / permutation bits-back / extension | neif 2.0 | -9.9 / -20.2 / -13.3 KB S | none | byte-identical archive | yes | N2 3.1 |
| census template form | neif 2.0 | -273 KB S vs no census transform, -111 KB vs 1.0's form, in a 256-cell-LSTM frame without transformer; -129 KB archive on windows without transformer | stream -47 MB, -4.4 h | full runs in a substitute frame | yes, not with the transformer | N2 3.3, 4.2 |
| census number-coder refinements | neif 2.0 | -32, -26, -37, -18, -10, -4 KB (not additive) | small | windows/block, no transformer | yes | N2 3.3 |
| three frozen BITLSTM sets | neif 2.0 | -109 KB S vs 32-cell online; replay vs none: -12 / -302 / -193 KB with weights counted twice | -0.4 to -1.6 h | two full runs; trace replay | yes | N2 3.5, 4.5 |
| SEMCACHE inputs of BITLSTM | neif 2.0 | -12 KB at 11 % | small | full run at 11 % | yes | N2 3.5 |
| byte LSTM removed | neif 2.0 | **+6.4 KB** S (estimate at 73 %), code -18.6 KB | -7 % instructions | full run at 73 % | yes | N2 3.6 |
| Bayesian term + SSE mixing | neif 2.0 | -5.6 KB at 11.5 % | small | partial | yes | N2 3.6 |
| extra final-mixer rows | neif 2.0 | -3.3 KB at 11 %, -6.4 KB at 30 % | small | partial | yes | N2 3.6 |
| mixer rates / normalisation | neif 2.0 | -2.4 to -6.9 KB each at 11 % | none | partial | yes | N2 3.6 |
| floor stage | neif 2.0 | -5.5 KB S | small | pair of full runs | yes | N2 3.6 |
| text rules (a/an, title, link, check digit) | neif 2.0 | -8.1 KB at 11 % without transformer; code +10.6 KB | stream -4.9 MB | partial, no transformer | yes | N2 3.4 |
| revision id / timestamp forecasts (from ex-girlfriend) | neif 2.0 | -23 KB S net | none | on the block | yes | N2 3.4 |
| computed values fed to transformer | neif 2.0 | -2.8 to -5.3 KB S (estimate), code +8.8 KB | window places | estimate after training | weak | N2 3.4 |
| new packer | neif 2.0 | -18,665 B S | +35 s / +31 s per start | same program | yes | N2 4.9 |
| hints/order coder | neif 2.0 | -12.8 KB S | none | | yes | N2 3.9 |
| program growth | neif 2.0 | +47,056 B (395,323 vs 348,267 packed) | | | n/a | N2 3.9 |

### 4.3 ex-girlfriend 2.0 / neif 3.1 (added 2026-11-24, slot 37b)

Details, quotes with file:line and our timing run: `docs/notes/37b-exgirlfriend2.md`. "EG2" = `U/ex-girlfriend` at
`origin/HEAD` 3748576 (`README.md`, `verification/`); "N31" = `U/cmix-neif-3.1` at 6ca2864.

**ex-girlfriend 2.0** (Ryan Landay with Claude and Codex, released 2026-11-18, LTCB only, "not a Hutter Prize entry").
archive9 88,983,124 + comp9 4,057,131 = **S 93,040,255** (−348,701 vs neif 2.0; payload −377,960, each program
+≈ 14.6 KB of research code and no PGO). 94.61 h / 95.13 h, peak RSS 24.29 GiB, Threadripper 3970X on a shared host,
T not stated. Same transformer container, BITLSTM weights, preprocessing and coder as neif 2.0; nothing trained. Five
model changes, all CPU-side, frozen as constants by `PORT_ENTRY 1` (`src/port_cfg.h`, `src/cmx_meas.h EntryApply()`):

| change | EG2 50 MB screen | RAM | time | isolated at full length? |
|---|---:|---|---|---|
| SEMCACHE geometry: 63 entries/bucket (15), 16 probes/table (4), ring 2^25 (2^24), history 2^26, re-rank 512 (128) | −5,573 B | +4.11 GiB per instance (computed) | search half alone (16 probes, re-rank 512): +1.19 % instructions ≈ one more release SEMCACHE, ≈ +0.6–2.3 h (measured here, note §4); 63-entry buckets scan ×4.2 more | no |
| 2nd SEMCACHE instance keyed on transformer layer 12 | −5,323 B alone, −10,675 with the geometry | +2.05 GiB at release geometry (fits: RSS stays at the clamp, the PPMd pool gives it up; measured), +6.16 GiB at EG2's | +1.29 % instructions at release geometry, ≈ +0.6–2.5 h + PPMd paging (note §4) | no |
| 3rd instance on the release key, other seed | −508 B on top | +6.16 GiB | not measured | no |
| fast-weight head on blocks 4–15 (neif: 12–15) | −2,355 B (8 blocks −1,985) | ≈ 9 MB | EG2 "≈ 3 h (estimated)"; measured here +2.66 % instructions (8 blocks +1.17 %), ≈ +4.5–6.8 h calibrated on the 3.0 h of the 4-block head (slot 02) | no |
| BITLSTM state no longer reset every 1,024 bits | −1,218 B, of which −761 B in the metadata blocks (measured here) | 0 | 0 (identical instruction count, measured) | no; ≈ −2 to −8 KB full stream (inference) |
| **all, full run** | (rows sum −14.8 KB) | **24.29 GiB** = 3 × 6.16 GiB caches + 5.8 GiB rest (computed) | **≈ 95 h** | yes (bundle) |

EG2's warning: "Do not add the rows to predict full-corpus savings" (the caches gain more as they fill); full/screen
ratio ≈ 25.6 (computed). The memory overrun is entirely the three widened caches; the extra RAM is taken from the PPMd
page pool (`ppmd_page::raum`) down to its 64 MiB floor and then the clamp is exceeded. None of its levers touches the transformer weights or the container, so they apply unchanged on top
of a retrained transformer (inference). In-limit subset on top of our p2l2x20 (BITLSTM + search half + one layer-12 cache
at release geometry): ≈ −135 KB (band −80 to −220 KB), ≈ +2.8 reference hours, RAM at the clamp (note §5).

**cmix-neif 3.1** (Oleksandr Dreval, 2026-11-14): neif 2.0 plus a data-free lossy re-quantisation of the weights
(`qat-snap`, container 3,744,629 → 2,535,202 B), a new container coder, a 3-bit-mantissa BITLSTM slot, a lowered RAM
clamp (3.5 GiB, PPMd pool ≤ 1 GiB) and packer/kernel clean-ups. Claimed **"projected" S = 90,969,263**; no archive was
produced, no full run is recorded, no submission or LTCB listing found. Measured here (2026-11-18): its weights score
2.29 vs 1.28 bits/token, ≈ +55 MB of payload (`board/log.md` 2026-11-18, `docs/notes/03-weights-stream-anatomy.md`
§2.1). Not credible as an entry; nothing in it is worth porting beyond two small output-neutral memory-leak fixes.

## 5. Training recipes

### 5.1 fx2-cmix-T (`U/fx2-cmix-T`)

* **Data**: `make_training_data.sh` runs the compressor with `--ppmd-only --save-ppmd-bytes
  --save-ppmd-probs --save-article-boundaries`; "around 300GB of disk space" (`README.md`). Articles are
  separate sequences; 1 byte = 1 token; vocabulary 205 (`training_recipes/train_6m.py`).
* **Model** (`train_6m.py`): 12 layers, d_model 192, `[KDA,KDA,KDA,attn] x 3`, window 1024, 3 heads x 64,
  d_mlp 768, RoPE, QK norm, ReLU-squared, skip + token-embedding connections, logit soft cap 15, prior
  embedding of the PPMd distribution. About 6 M parameters (5,868,864 int4 weights,
  `cpp_infer/COMPRESSION.md`).
* **Optimizer/schedule**: Muon for matrices (lr 5e-4, weight decay 0.1, momentum 0.95) + AdamW (lr 5e-4,
  wd 0.01, betas 0.95/0.99); optimizer batch 2^20 tokens, articles up to 2^17 tokens; 320 bf16 epochs
  (64 warm-up epochs with a multiplier cosine from 8x to 1x, then cosine to 0.025x), then 256 QAT epochs,
  then 16 fp32 QAT epochs at a small rate (FX; `train_6m.py`).
* **Hardware**: 8 x RTX 5090, 26 h (FX).
* **QAT**: modified ParetoQ; 15 weight levels (-7..7) with one bf16 scale per input channel, 256
  activation levels; embeddings and unembedding quantized too (FX; `training_recipes/quantize.py`).
* **Container**: v2 `FX2TFWC2`, 2,930,652 B: LZMA-style adaptive binary range coder, RoPE tables recomputed
  through a bit-exact port of CUDA `__nv_sinf/__nv_cosf` (`cpp_infer/COMPRESSION.md`).
* **Metric**: next-byte cross-entropy, 0.911 nats/byte quantized (FX); C++ engine reproduces the reference
  loss to -0.0052 % (`cpp_infer/REPORT.md`). No relation to S is given.
* **Reproducible from the repo**: trainer (`pysrc/`), recipes (`training_recipes/train_6m.py`,
  `train_6m_v2.py`, `quantize.py`, `quantize_sweep.py`, `cooldown.py`), lock file, and **checkpoints**:
  `models/6m.tch`, `6m-warmed-up.tch`, `6m-q4.tch`, `6m-q4-fp32.tch`, `6m-q4-fp32.tfwc2`, `8m.tch`,
  `10m.tch`. No recipe file and no result is given for the 8 M and 10 M checkpoints (not stated).

### 5.2 cmix-neif 1.0 (`U/cmix-neif-1.0/training`)

* **Data**: rows are dumped by build variants of the compressor itself (`tf/1_dump/trainmodes.patch`:
  stream, dump, priors). Package D: 593,115,275 rows (547,413,565 stream + 45,701,710 inserted),
  547,585,942 scored positions, 172,437 documents; `zeilen.dump` 7,117,383,300 B; priors
  `ppmd-probs.float16` **227,795,776,416 B** (N1T 1, 4). Dump run 22 to 25 min, prior run about 1 h on one
  i9-13900 core.
* **Model**: `poc8m_w2048`: V 208, d_model 192, 16 layers, 3 x 64 heads, d_mlp 768, window 2048, about
  7.8 M parameters (N1T 5, N1 3.1).
* **Schedule**: micro-batch 131,072 tokens per rank, optimizer batch 2^20; bf16 lr 5e-4 with cosine 8x ->
  1x over the first two thirds then to 0.025x; QAT lr 2.5e-6 with cosine 25x -> 1x after 257 scale-init
  batches; fp32 1e-7 to 1e-15. Shipped chain: 1,000 bf16 epochs in 8 warm-started sections over four
  stream forms (packages A to D) and windows 1024 to 2560 (last 200 on package D), lifting of 77
  subnormal rows, 32 QAT epochs, 6 fp32 epochs (N1T 5, `tf/3_train/chain/CHAIN.tsv`).
* **Hardware/time**: 4 x RTX 5090 class: about 6 min per bf16 epoch, 22 min per QAT epoch, 32 min per fp32
  epoch; a cold reproduction is estimated at about 215 h and "was not run" (N1T 1, 5). Whole project:
  about 2,800 GPU hours and 35,000 CPU hours, about 4,000 euros (N1 8).
* **Container**: v4, 3,716,667 B: bf16 rounding of raw tensors, counting trees, zero-row flags, 70 of
  12,288 dead MLP neurons removed, 86 collapsed attention rows zeroed (N1T 6).
* **BITLSTM**: 16 cells, 3,585 parameters; C++ replay of a trace of the first 418,837,176 bits (about
  20 % of the stream), 32 passes, lr 0.003 -> 0.00003; in-sample replay gain -71,842 B on a base of
  18,981,615 B (`bitl/record/training.txt`); then online at lr 0.0003 (N1 4.4).
* **Metric vs S**: no transformer loss is printed in the 1.0 documents; beehive quotes 1.2915 bits/token for
  it (BH 3.1). N1 5: "Only a compression run with a retrained transformer ... shows whether it is as good".
* **Reproducible**: upstream tree verbatim (`tf/tree_upstream/`, without `models/`), overlay
  (`tf/tree_overlay/`), dump/package tools, chain environments, export tools (`tf/4_export/`), BITLSTM
  replay trainer. **Not included**: development tree (BITLSTM trace writer, stamping tools), packages A to
  C, all checkpoints (sha256 only), priors and trace (N1 5, N1T 9).

### 5.3 cmix-neif-beehive (`U/cmix-neif-beehive/training/beehive`, BHT 12)

* **Data**: package D of 1.0, unchanged.
* **Model**: 1.0 geometry plus one KV head, value embeddings on layers 3/7/11/15, d_mlp 1024, prior-logit
  head, attention residuals (replace, block 2) (`cfg/phase1_bf16.json`).
* **Phase 1**: bf16 from random init (seed 1), one 2000-epoch learning-rate plan, stopped at epoch 930
  (step 550,082); 8 x RTX PRO 6000 Blackwell (96 GB), about 155 s per epoch, about 40 h. In-run evals
  (bits/token, `records/phase1/stdout.0.log`): e100 1.3242, e500 1.2991, e900 1.2688, e1000 1.2608,
  e1300 1.2443, e1344 1.2448. The same launch ran on to epoch 1344; the shipped parent is the epoch-930
  state.
* **Fisher allocation**: 48 batches of squared gradients per weight row, levels 2/3/4 bits, budget 1.00 of
  uniform 4-bit: 99.52 % 4-bit, 0.47 % 2-bit, 0.0025 % 3-bit.
* **QAT as cool-down**: 64 epochs (37,856 updates), Muon/AdamW moments carried, 256 scale-init batches,
  cosine multiplier 1 -> 0.025, **size term C1** (`tree/c1_rate_v2.py`: differentiable estimate of the coded
  size of every quantized row, lambda 2.7e-9 nats per weight bit, tau 0.25) on every update; 4 h 17 min on
  8 GPUs. QAT-mode evals 1.28994 / 1.28112 / 1.27277 at epochs 21 / 43 / 64.
* **fp32**: 1 epoch at lr 3e-6, then "strict deployed" evaluation: 1.26970 at window 2048, **1.27404 at
  window 1536** (shipped).
* **Container**: v4 with mixed-precision row encoding, 3,649,198 B.
* **Metric vs S**: the executed scripts use the proxy
  `dS = 822000*100*(H/1.2915 - 1) + 2*(C - 3716667) + 12013`
  (`records/scripts_executed/mf_run.sh`, `a3_run.sh`), i.e. 822 KB of S per 1 % of cross-entropy. That is
  0.93 of the transformer-alone figure N x H / 8 = 884 KB per 1 % (computed), the "proxy slope" used in
  section 7. Proxy
  S 94,679,539 vs measured **94,705,591**: 26,052 B off, 2.1 % of the predicted gain (computed). The
  measured build also changed three CM settings, so the agreement is for the bundle.
* **Reproducible**: `tree/` (trainer scripts), `cfg/`, `scripts/reproduce.sh`, `export/`, `records/`
  (logs, configs, checksums). From the fp32 checkpoint on the export is byte-exact; GPU stages are not.
  **No checkpoints** are published (container only, in Git); the optimizer state is not published (N2T 5.2).
  `records/scripts_executed/a3_run.sh` is a later arm from the epoch-1344 parent with 192 QAT epochs; its
  result is not in the repository.

### 5.4 cmix-neif 2.0 (`U/cmix-neif-2.0/training`)

* **Data**: `tf/1_dump/trainmodes.patch` (391,504 B) restores five run modes on the entry's own source
  (stream, dump, priors, bed, BITLSTM trace); `tf/2_package/build_package.sh` builds the package. Dump
  543,832,786 rows; 488,038,367 training tokens; 487,298,491 scored positions; `zeilen.dump`
  6,525,993,408 B; priors `ppmd-probs.float16` **203,023,960,672 B** (416 B per token), about 118 GB under
  `zstd -3`; `pkg.tar` without priors 7,026,718,720 B. Needs 1 core, 50 GiB RAM, 245 GiB disk; 6 h 18 min on
  an EPYC 7502P (N2T 1, 3, 4).
* **Start state**: beehive's container turned back into a training state by `tf/3_train/container_to_tch.py`
  (dequantize, 102 pruned neurons re-inserted, embedding rows 208..215 zeroed); fresh optimizer moments
  (N2T 5.2).
* **Chain** (N2T 5.3, `tf/3_train/chain/*.json`, lr 5e-4 x multiplier):

  | stage | epochs | multiplier | cards | wall | eval bits/token (in-sample) |
  |---|---:|---|---:|---:|---:|
  | b1 bf16 | 100 | 0.1 -> 1 over 2 %, cosine to 0.025 | 4 x RTX 5090 | 7.4 h | 1.3475 |
  | b2 bf16 | 100 | cosine 1 -> 0.025 | 8 | 6.1 h | 1.3450 |
  | b3 bf16 | 400 | about 1 throughout (not cooled) | 8 | 18.7 h | 1.3774 |
  | Fisher + init | | budget 1.00: 0.25 % of 39,355 rows 2-bit, 0 at 3-bit | 1 / 8 | minutes | |
  | QAT + size term | 96 | cosine 1 -> 0.025, lambda 2.7e-9, tau 0.25, int4/int8, 256 scale batches | 8 | 12.2 h | 1.4343 (e32), 1.4198 (e64), 1.4095 (e96) |
  | fp32 | 16 | lr 1e-7 to 1e-15 | 8 | 4.6 h | **1.4051** strict |

  Micro-batches of 131,072 tokens; activation checkpointing in QAT/fp32 to fit 32 GB cards.
* **Author's own reading** (N2 4.3): after b1 the model "had already fully adapted"; further bf16 epochs
  "brought almost no gain" and "ran only because the training was already running".
* **Export** (N2T 6): reference file 43,087,894 B -> v3 3,777,558 -> dead neurons (none of 16,384) -> v4
  3,769,904 -> v5 entropy coding 3,767,643 -> NP2 permutation coding 3,744,629 B. Writer in Python
  (`tf/3_train/export/np2/np2_container.py`, NumPy only, 3.5 min) and C++ (`tf1_np_codec.cpp`, needs the
  development tree's container reader).
* **BITLSTM** (N2T 7, `bitl/README.md`, `bitl/record/training.txt`): trace of 1,694,239,343 records
  (277,855,252,272 B, about 18.5 h to write); three zones; PyTorch trainer, 256 windows of 1,024 bits per
  Adam step; metadata set 16 cells, 1,024 epochs, lr 1e-2 -> 1e-4; text sets 32 cells, 256 epochs, lr
  3e-3 -> 3e-5; fine-tuning on weights rounded to 3 or 4 mantissa bits. Replay gains (weights not counted)
  -18.0 KB / -323.9 KB / -212.0 KB. GPUs: RTX 3060 (30 min), RTX 5060 Ti (4.4 h, 2.7 h).
* **Metric vs S**: the trainer's cross-entropy is "in-sample, a record of the runs and no measure of the
  compression" (N2T 5.3). BITLSTM: "A replay shows the order of such figures; the coder can differ"
  (N2 4.5). No proxy formula is given for 2.0.
* **Compute**: about 2,000 GPU hours and 13,000 CPU hours in 24 days, about 1,500 euros (N2 8).
* **Reproducible**: dump patch and build script, package tools, trainer scripts (`tf/3_train/tree/`, each
  change marked `# 2.0`), executed configs and result JSONs (`tf/3_train/chain/`), `reproduce.sh`, export
  tools, BITLSTM tools and the three weight files (`bitl/record/*.nblb`). The start container is in the
  beehive repository. **Not included**: the compressor's development tree (writers of the hint package,
  order residual and PGO profile), the training package and priors (about 210 GB), all checkpoints (sha256
  only), the trace (about 300 GB) (N2 5, N2T 9). The dump tools need 50 GiB RAM in the package checks.
  Whether `container_to_tch.py` accepts the NP2 container of 2.0 (as opposed to beehive's v4) is not stated;
  `np2_container.py read` decodes NP2 to raw tensors.

Ex-girlfriend, cmix-wolf P14 and cmix-views trained nothing; they reuse 1.0's or beehive's weights (EG
"Headroom and scope", WF, CV).

## 6. Stated open opportunities and negative results

### cmix-neif 2.0

| item | statement | source |
|---|---|---|
| transformer size and quantization | "do not seem optimal for this entry ... No width, depth or bit budget was compared on the stream of this version"; listed as not measured | N2 4.3, 6 |
| new transformer in isolation | "never measured" against the 1.0 transformer on the same stream | N2 4.3 |
| SEMCACHE as an input of the transformer | not measured | N2 6 |
| 48 BITLSTM cells for text 1 | -28 KB in training, about -11 KB of S after larger weights (computed) | N2 6 |
| attention window beyond 2048 | 2560: about -13 KB at 39 % for +5.5 % instructions (1.0 model) | N2 6 |
| extra bf16 epochs | 500 further epochs after the first 100 "brought almost no gain" | N2 4.3 |
| SEMCACHE run time | "not measured in the final form" | N2 4.1 |
| census form on unchanged pages | pages both census forms leave the same cost 120 to 160 KB more (50 to 90 KB on 503 pages that stay text, about 60 KB before the first census record) | N2 4.2 |
| repeated edit comments | about neutral, between -5.3 and +6.5 KB | N2 3.4 |
| byte LSTM | removal costs only +6.4 KB for -7 % instructions | N2 3.6 |
| dead-neuron removal | found none in this model | N2T 6 |
| PGO profile | recorded on an earlier source state; 18 changed functions compiled without profile | N2T 8 |
| `ERRORS.md`, `CHANGES.md` | no compression or speed items beyond the README | |

### cmix-neif 1.0 (N1 6 and body)

* Transformer output not refreshed after alias rows, so the first text byte uses the output of the row
  before the alias block although training scores the last alias row: not measured.
* Link context ignores lower-case links: 375,169 such links to 24,950 pages; 5,025 pages have no link
  context; both spellings would give 9.3 % more link-context tokens: not measured.
* 53,290 of 365,746 link-context pieces (14.6 %) come from links to longer titles: not measured.
* "I did not examine whether a different article order would yield more rows behind the title" (N1 4.2).
* Gate: "not measured on a full run"; prompt injection: "no separate figure" (N1 3.1).
* Negative / poor trades: byte LSTM of 96 or 112 cells "gained only a few KB" for about an hour each
  (N1 4.10); a new alphabet symbol costs "several KB up to a few tens of KB" (N1 4.6); redirect block in
  front costs 90 KB by itself; compact buckets +10 to 13 KB for -2 GiB; removed models +12 KB for
  -393 MiB (N1 3.3); window 3072 worse than 2560 (N1 4.1); the 215 h cold-start recipe "was not run".

### fx2-cmix-T

* Higher or lower weight precision than 4 bits: "higher didn't decrease loss enough ... lower increased
  the loss too much"; window 512 worse, 2048 "too slow"; KDA shares other than 75 % worse; several
  architecture choices "we didn't check if it actually helps"; symmetric vs asymmetric int4 range not
  compared (FX).
* Weight coding: order-1 context for int4 weights gives 3.7858 vs 3.7860 bits ("essentially i.i.d.");
  per-tensor frequency tables worse (`cpp_infer/COMPRESSION.md`).
* Engine: packed int4 weights have a higher theoretical bound but measured 306 to 371 K cycles vs 253 K
  unpacked; huge pages neutral in that container; engine at 60.6 % of its theoretical maximum
  (`cpp_infer/REPORT.md`, `cpp_infer/OPTLOG.md`).

### cmix-neif-beehive

* Size term on the last 21 QAT epochs only: lower cross-entropy (1.26051) but container +725,709 B; lost
  on the S proxy by 590,668 B (BHT 12.4, `matched_finish_packet.json`).
* Prefetch 12 KB slower; sparse/attention prefetch distances, a spill-free `pv_int_pairs3` and
  nibble-packed dense weights "neutral or slower" (BH 3.4).
* BITLSTM not retrained for the new transformer; PGO profile is upstream's and no longer matches (BH 3.5).
* Phase 1 kept improving to epoch 1344 (1.2448) but the epoch-930 state (about 1.2664 by interpolation,
  computed) was the parent; the later arm's outcome is not recorded (section 5.3).

### ex-girlfriend

* W3 larger tables: -118 B on 12 MB, -5,496 B on the 160 MB prefix, for several GiB of table memory that
  displaces PPMd frames (EGA).
* Earlier zmix screens: per-feature RMS preconditioning -133 B at 20 MB, schedule -156 B combined, direct
  final-mixer wiring -463 B (EGA).
* The release build drops PGO; no isolated PGO comparison (EG "Build recipe").
* Full release: 61 h / 67 h and 9.965 GiB on its host; "does not establish ... hardware eligibility" (EG).

### cmix-views

* Exceeds the limits as measured: 14.0 GiB peak RSS, 58.3 h / 54.8 h (CV, VERIFICATION.md). "LSTM-reference
  interface code is present but was inactive in the measured run" (`U/cmix-views/CHANGES.md`). No ablations.

### cmix-wolf P14

* kGate 0.35 is "proven inert on this engine" (WF); the whole graft is -28,370 B of S (0.030 %).

## 7. Analysis (inference, not upstream fact)

Everything in this section is this document's judgement. 1 % of S is about 0.93 MB.

### 7.1 Three quantitative observations that frame the choices

1. **The transformer alone already accounts for almost all of the text coding.** 2.0 strict cross-entropy
   1.4051 bits/token x 487,298,491 scored positions / 8 = 85.59 MB (computed). The actual payload of the
   same text is about 82.9 MB (85.42 MB minus about 2.5 MB for the two gated blocks, section 2). So
   everything else together (context-model bank, mixers, SSE, fast-weight head, SEMCACHE, BITLSTM, end
   stages) removes about 2.7 MB (3.1 %) from what the transformer, which already reads PPMd and the match
   model, gives on its own. Of that, BITLSTM is about 0.54 MB by trace replay and SEMCACHE about 0.74 MB by
   a full-run pair (not additive), leaving on the order of 1.4 MB for the context-model bank and mixers.
   Caveats: the eval is in-sample by design and the authors call it "no measure of the compression"; the
   subtraction mixes a GPU evaluation with a coder run. For 1.0 the same arithmetic gives 88.40 MB
   transformer-alone against a total payload of 87.90 MB that includes the 5.16 MB metadata block.
2. **Marginal exchange rate of weight bytes, from the one experiment that sampled it.** In beehive's matched
   finish, 725,709 B more container bought 0.01352 bits/token = 0.925 MB of cross-entropy, about 0.86 MB of
   S at the proxy slope (computed). One container byte costs 2 bytes of S and returned about 1.2 bytes of
   payload, so at that operating point bytes spent on weight precision do not pay. Only two points of this
   curve exist (size term always / last 21 epochs), both at lambda 2.7e-9.
3. **Exchange rates of time already measured**: SEMCACHE about 146 KB per hour (730 KB / 5 h); fast-weight
   head 32 to 71 KB/h; window 2048 -> 2560 about 13 KB at 39 % for about 2.7 h; byte LSTM 6.4 KB for 2.2 to
   4.8 h; stream shortening 0.094 h per MB. Nothing gives the rate for transformer capacity itself.

### 7.2 Directions judged able to yield more than 1 % of S

| # | direction | reasoning and evidence for | evidence against / risk | cheap first experiment | falsified if |
|---|---|---|---|---|---|
| 1 | **Re-optimise transformer size, bit budget and size-term strength for the 2.0 stream** | The author says the form was inherited and never examined (N2 4.3, 6). The beehive bundle was worth 1.2 MB with a *smaller* container. Observation 2 says the precision/size trade has only two samples. The cooled bf16 state (1.3450) and the shipped quantized model (1.4051) differ by 0.060 bits/token (4.5 %) = 3.66 MB of transformer-alone cross-entropy (computed); fx2-cmix-T reports a 2.6 % quantization gap. | Time: only 5.3 h of headroom; +9 % rows cost 1.3 h. fx2-cmix-T found more than 4 bits not worth it. The in-sample metric may flatter large models less after QAT. | Rebuild package (6.3 h CPU, 245 GiB). From the shipped container, run QAT finishes at 3 to 4 lambda values and one or two geometries (d_mlp, depth) for about 100 bf16 epochs each (b1 took 7.4 h on 4 cards). Rank by `0.93 x dCE x N/8 + 2 x dContainer`, the beehive proxy that matched to 26 KB. | No variant beats the shipped one by 0.4 MB on the proxy at equal or lower rows-times-cost. |
| 2 | **Rebalance CPU time from the context-model bank to the transformer** | Observation 1: about 25 h (inferred) of context models, PPMd, mixers and BITLSTM plus about 5 h of SEMCACHE buy about 2.7 MB in all, of which roughly 1.4 MB is the context-model bank and mixers. Precedents: byte LSTM removed for +6.4 KB and -7 % instructions; two models removed for +12 KB (N1 3.3). The limit "decides how much model fits" (N2 3.8). | The time split is inferred, not measured. The transformer's gain per extra hour and per extra container byte is unknown. Components interact. | Instrument a build (perf counters per component over a 10 to 20 MB mid-stream window) and ablate component groups to get KB per hour for each; compare with the proxy gain of a model with matching extra row cost from direction 1. | Every CM group costs less than about 100 KB per hour to remove, i.e. it is as good as SEMCACHE's rate. |
| 3 | **Finish training properly** (longer schedule, cooled parent, longer QAT) | Beehive's bf16 curve still fell from about 1.2664 (e930) to 1.2448 (e1344): 0.0216 bits/token = 1.48 MB (computed) on 547.6 M tokens. 2.0's QAT evals were still falling 0.010 per 32 epochs. 2.0's b3 parent was not cooled (1.3774 vs 1.3450). | The 2.0 author reports almost no gain from 500 more bf16 epochs. A bf16 gain need not survive int4 (capacity). Beehive's own e1344 arm has no recorded result. Costly: 12 h per 96 QAT epochs on 8 cards. | One QAT finish from a cooled bf16 parent (b2-like state) with 192 epochs; compare strict eval with 1.4051. | Strict eval improves by less than 0.008 bits/token (about 0.45 MB). |
| 4 | **Give the transformer cross-document memory** (merge neighbouring articles into one document, or carry KDA state) | The article order places similar articles next to each other, yet the transformer context resets at every article except redirect runs (N1 3.1, 4.5). SEMCACHE's 0.77 % shows that states from outside the window and from other articles carry usable information. The upstream loader already has `max_merge_tokens` (`U/fx2-cmix-T/pysrc/data.py`, lines 343-350; set to `None` in the recipe), and redirect merging is a working precedent. | Window 2560 vs 2048 gained little, so long in-document context is weak; merged documents shift RoPE positions and consume window places; needs retraining and a coder change. | On GPU only: evaluate the existing model on pairs of adjacent articles with and without the reset, then fine-tune about 50 epochs with merging on and compare cross-entropy. | Fine-tuned gain below 0.005 bits/token. |
| 5 | **SEMCACHE inside the model, and a larger or better cache** | Author-listed (N2 6). SEMCACHE is a hand-built post-hoc stage; its gain per MB of stream was still growing while the memory filled and reached -1.9 KB/MB (N2 4.1). | Circular dependency (cache keys come from the transformer being trained); 2.2 GB of RAM is already taken from PPMd and RSS is at 9.77 GiB; +5 h already spent. | Offline: dump last-layer states for a 50 MB slice, replay the cache in NumPy, and measure how the gain changes with ring size, key width and neighbour count before touching the coder. | Replay shows less than 150 KB of additional full-stream gain from any cache change. |
| 6 | **More and better derivable context rows** (lower-case links, exact-title filter, alias-row refresh, article order chosen for link context) | Four author-listed, unmeasured items (N1 6, 4.2). Losing the title rows cost a trained model 0.8 to 0.9 MB, so the model leans heavily on fed context. | Each needs retraining; inserted rows cost window places and time; individually likely tens of KB. | Implement the three link-context fixes in the dump tools, fine-tune 100 epochs, compare cross-entropy on affected pages only. | Combined proxy gain below 150 KB. |
| 7 | **Shorten the stream to buy time** | 0.094 h per MB; the census transform bought 4.4 h. Time converts into capacity (directions 1, 2). | Each new marker symbol costs KB to tens of KB (N1 4.6); the easy templates are done. | Measure which page classes still have high template redundancy (image pages, disambiguation pages, calendar block are already cheap at 0.54 to 1.14 bits/byte, so the lever is their length, not their rate). | No class offers more than 5 MB of stream reduction. |
| 8 | **Change the transformer's unit from bytes to dictionary codes** (speculative) | The stream is already word-coded; fewer rows per word would cut transformer time roughly in proportion and free hours. | Vocabulary tables would cost container bytes twice; breaks the engine, the prompts and SEMCACHE; nothing in the documents measures it. | Paper study of the code-length distribution of the stream to bound the row reduction before any training. | Row reduction below 25 %. |

Directions 1 to 3 share one piece of infrastructure (package build + trainer + proxy) and are the only ones
with direct numerical support in the documents.

### 7.3 Directions that look exhausted or too small

* Weight entropy coding: int4 weights are i.i.d. to 0.0002 bits; the last three container formats gave
  43 KB together.
* Packer and program size: whole packed program is 0.35 MB; the last packer generation gave 18.7 KB.
* BITLSTM size: 48 cells is worth about 11 KB.
* Mixer learning rates, clamps, extra rows, Bayesian term: 2 to 7 KB each at 11 %.
* Attention window beyond 2048: about 13 KB at 39 % for +5.5 % instructions.
* Online byte LSTM: worth 6.4 KB.
* Fast-weight head variants: 71 KB for 1 to 2.2 h in total; four blocks vs one was 5.4 KB on 100 MB.
* Bigger context-model tables: 5.5 KB on 100 MB, and RSS is at 9.77 GiB of 10.
* P14's CM levers: 28 KB. cmix-views' mechanisms: 248 KB of archive for 14 GiB and 58 h.
* Metadata block and census blocks: 5.3 MB in total, so a 1 % gain of S would need about 18 % off all of
  it after two rounds of dedicated work.
* Engine micro-optimisation (prefetch distances, packed weights): repeatedly neutral or slower.

## 8. Licences and attribution obligations

| repo | licence | files | notes |
|---|---|---|---|
| cmix-neif-2.0 | GPL-3.0 **only** for the work as a whole | `LICENSE`, `NOTICE.md`, `CHANGES.md` (GPL section 5a notice), `training/ATTRIBUTION.md`, `third_party/README.md` + licence texts | Third-party parts: emhash MIT, LLVM SmallVector/AlignOf Apache-2.0 with LLVM exception and NCSA, PyTorch changes BSD-3-Clause, avx/sse_mathfun zlib, xxHash BSD-2-Clause; `log1p` from glibc LGPL-2.1-or-later (Sun notice kept); `prof_input/` is enwik9 text under GFDL / CC-BY-SA (N2 9) |
| cmix-neif-1.0 | GPL-3.0 only | `LICENSE`, `NOTICE.md`, `CHANGES.md`, `training/ATTRIBUTION.md` | same third-party set (N1 9) |
| cmix-neif-beehive | GPL-3 | `LICENSE`, `NOTICE.md` ("Changes in cmix-neif-beehive"), upstream README kept as `README_cmix-neif-1.0.md` | new files carry no copyright header of their own (N2 `training/ATTRIBUTION.md` section 7) |
| ex-girlfriend | GPL-3.0-only | `LICENSE`, `NOTICE.md`, `EX-GIRLFRIEND.md` (changed-file inventory), `third_party/` | modifications by Ryan Landay with Claude and Codex (EG) |
| cmix-views | GPL-3.0-only for its modifications | `LICENSE`, `NOTICE.md`, `CHANGES.md`, `third_party/` | |
| cmix-wolf-2 | GPL-3.0 | `LICENSE`, `NOTICE.md`, `CHANGES.md` | contains ex-girlfriend source files without naming that project (section 0, item 2) |
| fx2-cmix-T | GPL-3 (`LICENSE`) | `LICENSE` | source files name no author; attribution to Vladimir Ivanov rests on the prize page and the publishing account (N1 `training/ATTRIBUTION.md` section 7) |
| cmix-lex | GPL, version 3 text in `LICENSE`; README: "follows the GNU General Public License terms used by the upstream" | `LICENSE`, `README.md` | `fxcm_v26` is unpublished elsewhere; its header grants GPL-2-or-later (N1 9, ATTRIBUTION section 7) |
| fx2-cmix | GPL, version 3 text in `LICENSE`; README names no licence | `LICENSE` | |

All nine `LICENSE` files are the same GPL version 3 text (identical md5).

Obligations for a derivative of cmix-neif 2.0 that we publish:

* Distribute under GPL-3.0 (version 3 only is the safe reading: ex-girlfriend's parts are GPL-3.0-only),
  with complete corresponding source, keeping every inherited copyright, licence and provenance notice.
* Add a dated modification notice of our own (GPL-3 section 5a), as each fork did in `CHANGES.md`/`NOTICE.md`.
* Keep `third_party/` licence texts and the `NOTICE.md` descent table; extend the table with our sources.
  If anything is taken from cmix-wolf-2, credit Ryan Landay for E1/E3b and the `port_cfg.h` switch frame.
* Do not relicense `prof_input/` (Wikipedia text).
* **Open provenance point inherited by every fork**: the container loader recomputes RoPE tables with
  Ivanov's transcription of NVIDIA libdevice `__nv_sinf/__nv_cosf` (`src/tf1/weights_io_compressed.cpp`).
  libdevice is under the CUDA EULA, which forbids reverse engineering and derivative works; whether the
  transcription is covered "is not settled" (N1 `training/ATTRIBUTION.md` section 7, item 6; repeated in
  N2 `NOTICE.md` and EG). Replacing it changes the decoded weights. A container format of our own that
  stores or otherwise derives the tables would remove the question at a size cost; fx2-cmix-T measured
  about 660 KB for one fallback (rounded sine plus coded ulp deltas, `cpp_infer/COMPRESSION.md`).
* Other recorded gaps: no pinned versions for cmix, cmix-hp, phda9; four inherited files without a
  copyright header; training-time Python packages are not shipped (N1 `training/ATTRIBUTION.md` section 7).
