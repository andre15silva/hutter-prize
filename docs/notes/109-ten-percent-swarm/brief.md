# Slot 109 shared brief (5 grounding agents)

### anatomy
**Bit anatomy of S ≈ 92.96 M (current best). Sources: docs/notes/45, 84, 87, 89, 90, 82, 53, 02, 11-round2 and 28; slots 102 and 104 are on their branches.**

**1. What S is made of** (sources: 11-round2 §C, README; container = slot 80's ≈ 3.47 MB, derived from the program sizes)

| item | MB of S | share |
|---|---:|---:|
| Coded payload: the 501.06 MB coder stream, which is the dictionary-transformed enwik9, ≈ 0.50 of the raw bytes | ≈ 85.5 | 92.0 % |
| Transformer weights, **counted twice** (once in comp9, once in archive9) | ≈ 6.94 | 7.5 % |
| Programs 0.395 + dictionary hints 0.046 + order residual 0.041 | 0.48 | 0.5 % |

The payload is 0.684 bits per raw byte. Weights cost about 6 bits of S per parameter (3.0 bits/weight × 2 copies).

**2. Payload by content class** (slot 45 M1, full stream calibrated by zone, p2l2x20 payload 85.80 MB; bits/B is per stream byte)

| class | stream MB | payload MB | bits/B | int4 gap share, MB (≈ recoverable by bf16 fidelity) | learnable vs novel (evidence) |
|---|---:|---:|---:|---:|---|
| prose | 251.3 | 52.37 | 1.67 | 1.57 | Mostly word choice. CPU stack only −2 % over the transformer. Novel 12-grams are 93 % of rows (89 §1) |
| links | 113.9 | 16.53 | 1.16 | 0.79 | Link targets are a choice. Title recall and cross-page lists are ≤ 0.15 MB (14, 76) |
| spelled/rare words | 20.0 | 4.14 | 1.65 | 0.15 | About 36 % of the bits are first occurrences at ≈ 24 bits/word (87). Repeats cost 5.2 bits per run; the recall ceiling is ≈ 70–90 KB (84) |
| templates/infobox | 26.9 | 2.58 | 0.77 | 0.17 | Field-value recall ≈ 0 (84). Schema ≤ 48 KB (82) |
| XML metadata blocks (no transformer) | 13.0 | 2.53 | 1.55 | – | Timestamps and census residuals. Typed-model ceiling < 0.1 MB (09, 53) |
| numbers/dates/IDs | 8.2 | 1.73 | 1.69 | 0.05 | Novel facts. Progressions ≤ 0.1–0.3 MB (82) |
| wiki markup | 18.9 | 1.42 | 0.60 | 0.07 | Deterministic markup costs 4 KB in total (45 M5) |
| tables | 19.6 | 1.38 | 0.56 | 0.09 | Already cheap |
| Unicode + interlanguage | 17.8 | 1.68 | 0.71–0.80 | 0.11 | Relative int4 gap is highest here (10–12 %) |
| page heads, redirects, text start | 11.5 | 1.46 | 0.87–1.26 | 0.05 | – |

Two further slices of the same payload:
- **By zone** (02 §5): articles 1 hold 51.0 MB, articles 2 hold 25.4 MB, the census/image/Wikipedia/disambiguation pages hold 4.8 MB, the calendar block 0.92 MB. Rates drift upward later in the stream: links 1.13 → 1.33 bits/B and numbers 1.66 → 2.19.
- **By token type** (share of article bits): dictionary-code bytes 66 %, spelled letters 12.9 %, spaces 4.2 %, markup 4.4 %, digits 3.6 %, case marks 3.1 %.

**3. Already-seen material vs novelty** (84, 89, 102)
- **Already-seen material is essentially free.**
  - Bytes inside matches of length ≥ 32 are 18.8 % of bytes but only 8.4 % of bits (≈ 7 MB). 86 % of that is paid where the copy ends. A reference code's floor is above what the coder pays now.
  - Calendar twin lines cost about 21 bits each, and the description part only 1.5–2 bits.
  - Hindsight re-mixing of the final stages gains ≤ 0.011 % (45 M2). The skip path costs 335–525 KB in total, of which ≤ 16 KB can be reached (104).
- **The cost is concentrated in surprising bytes, but has no heavy tail.** Half of all bytes cost < 0.1 bit. The 12 % of bytes costing ≥ 4 bits carry 58 % of the bits (≈ 50 MB). Only 1.8 % of bits come from bytes costing more than 12 bits.
- **The int4 gap is spread evenly over novel text.** Novel 12-grams carry 98 % of the gap. Per document the relative gap is 3.8–9.2 %. There is no subset you could target.

**4. How much is learnable from 1 GB vs irreducible.** There is no direct measurement of the entropy floor. These are the bounds that exist:
- **The CPU stack (CM, mixers, SSE, BITLSTM, SEMCACHE) is worth −2.9 MB in total** over the transformer alone, and is at its bound to within tens of KB (45). Anything beyond that must come from the transformer's predictions.
- **bf16 parent vs int4 at the same parameters: 3.2 MB** (0.069 bits/token). This gap is lost capacity priced per byte: −0.02 to −0.05 bits/token per container MB on a linear frontier. It is not local noise (89 §2, 90).
- **Parameter scaling, if weights were free:** β = 0.07–0.17 bits/token per e-fold of parameters. 2× parameters gives −2.3 to −5.4 MB (28, 45 M3b). Extra parameters pay only below 1.0–2.7 bits/weight; today's storage is 3.0.
- **Training length is saturated.** Going from 60 to 120 epochs gave −0.0027 in bf16, of which about 20 % survives QAT (28). Extra epochs mostly buy memorisation, at 0.5–1.8 bits of data per marginal parameter (28).
- **First occurrences of names, numbers and metadata values (roughly 5–6 MB)** are effectively irreducible for a zero-byte or CPU model. The shipped transformer, in context, already beats every alternative carrier tried (82–87).

**5. Where 9 MB could physically come from**

9 MB needs ≈ 0.19 bits/token of transformer cross-entropy at today's pass-through of 0.765 (0.15 if every bit reached the archive). That is about 13.5 % of 1.41 bits/token. The constraints by source:
1. **Prose + links are 68.9 MB (80 % of the payload).** 9 MB means cutting them by 13 %. All the other classes together hold ≈ 17 MB, of which at most ~1 MB looks reachable.
2. **Weights are 6.94 MB of S.** Halving bits/param at equal cross-entropy gives −3.5 MB. This is the largest single lump outside the payload.
3. **Capacity is the only payload lever above 3 MB.** At today's 6 bits of S per parameter, 2× parameters costs +6.9 MB to gain 2.3–5.4 MB. 9 MB needs roughly 3–5× effective parameters at ≤ 1–1.5 stored bits/param with bf16-level quality.
4. **Time blocks scaling as well.** Transformer matmuls take ≈ 15.3 h; the CPU stack uses most of the remaining ~37 h for −2.9 MB plus the metadata coding (≈ 80 KB/h). Only ≈ 2.5 h are spare, and the best measured buyers return 48–85 KB/h (≈ 0.2 MB total). A 3× model would need about 30 h taken from the CPU stack.
5. **Everything else is spent:** programs (0.48 MB), metadata (≤ 0.1 MB), structural markup (4 KB), and repeats and recall (≤ 0.1 MB each).

**Conclusion:** a 10 % gain can only come from cheaper bits per parameter combined with many more effective parameters inside a reallocated time budget, applied to novel prose and link choice.

### envelope
**Decode-time compute envelope.** This is a reading-only brief: nothing was run. "h" means reference-machine hours, i.e. the committee's EPYC 7B13 (Zen 3), Geekbench T = 1284, limit 54.52 h. A row is one transformer step: 487.9 M of them, of which 56.0 M are inserted rows that are fed to the model but not coded.

**1. Where the 49.2 h of cmix-neif 2.0 go** (perf profile, `docs/notes/02-l1-harness.md` §3)

| component | h | µs/row | note |
|---|---|---|---|
| transformer, int4×int8 matmuls | 15.3 | 113 | about 6.3 M MACs/row actually executed (9.3 M params; the MLP down-projection is sparse, about 14 % active), so about 17 MAC/cycle |
| windowed attention (4 layers, window 2048, 1 KV head) | 5.9 | 44 | fp32, compute per row; batching does not shrink it |
| KDA (12 layers, 3×64×64 state) | 3.4 | 25 | |
| norm, head, glue | 1.9 | 14 | |
| **transformer total** | **26.5** | **195** | 54 % of article time |
| fast-weight head | 3.0 | 22 | IPC 0.86, memory-bound |
| fxcm context maps / own mixers+APM / rest | 8.8 / 2.7 / 0.7 | | IPC 0.94, DRAM-latency-bound |
| other CMs (match, word, indirect) | 0.7 | | |
| PPMd (also the transformer's prior input) | 1.0 | | 14 GB sparse page file, about 2 TB written |
| layer-0 mixers 2.2, final mixer+SSE 0.25, BITLSTM 0.9 | 3.35 | | |
| SEMCACHE | 1.4 | | grows as it fills |
| exp/log, coder, misc | 1.05 | | |

- **Our candidate:** about 52.1 h (95 % interval 50.0–54.3), from slot 88 / README. That is +2.85 % instructions over the leader, leaving about 1.4 h under our ≤ 53.5 h rule.
- **Inserted rows:** they are 11.5 % of rows, so about 3 h of transformer time.
- **What the CPU stack buys:** all CM, mixer, SSE, BITLSTM and SEMCACHE parts together save −2.9 MB in article text (1.369 → 1.322 bits/byte, −3.4 %). They also code the metadata blocks (2.5 MB, no transformer there). Source: `docs/notes/45-headroom.md`. That is about 20 h for about 3 MB, roughly 145 KB/h on average. The fxcm marginal value is 130–190 KB/h (02 §4). Speculative batching in the decoder saves only ×0.92 of transformer time (slot 08). Bit-exact speedups such as prefetch or PGO came out at noise level (slots 15, 88).

**2. What one judge core gives** (Zen 2 microbenchmarks in `upstream/fx2-cmix-T/cpp_infer/MACHINE.md`; Zen 3 figures are inferred)

| resource | value |
|---|---|
| ISA usable on the judge | AVX2+FMA only. Zen 3 has no AVX-512 or VNNI (`docs/community.md` B.5). The engine uses `maddubs`/`madd` (`src/tf1/opt`). |
| int8 MAC peak | 32 MAC/cycle on Zen 2 (single madd pipe), about 105 GMAC/s at 3.3 GHz. Zen 3 may have 2 madd pipes (unverified). |
| fp32 FMA peak | 16 MAC/cycle, about 107 GFLOP/s |
| bandwidth L1 / L2 / L3 / DRAM | 64 / 25–31 / about 22 B/cycle (about 75 GB/s) / about 5.6–6 B/cycle (about 19 GB/s) |
| L3 capacity | Zen 2 CCX 16 MB, knee at about 10–12 MB. Zen 3 has 32 MB per CCD, possibly shared with other cloud tenants. A co-tenant streaming over 4 MB cost up to −38 % throughput on Zen 2 (REPORT.md §5). |
| today's transformer hot set | about 6–7 MB (arenas at 1 byte/weight, plus KV rings and KDA states) |

**3. RAM and disk** (community.md B.3–B.4, landscape, slot 16)

- **Limits:** peak RSS ≤ 10 GiB = 10,737,418,240 B. The cgroup is 16 GiB including page cache, with no swap. There is a 100 GB temp disk.
- **Today's peak is 9.78–9.79 GiB:**
  - SEMCACHE about 2.05 GiB
  - PPMd frame pool 0.06–4 GiB, which takes whatever RAM is left
  - CM tables and everything else about 5.8 GiB
  - transformer under 0.05 GiB
- **Marginal value of RAM:** at most about 30 KB/GiB (SEMCACHE) and about 6 KB/GiB (CM tables). RAM is not binding at the margin.

**4. How big a model fits in about 54 h if the CM part is cut**

Assumed budget:
- Rule: 53.5 h.
- Kept: PPMd 1.0 h, coder, minimal mixing and the metadata-block models, about 2.5 h together.
- That leaves about 51 h for neural work: 376 µs/row, about 1.24 M cycles at an assumed 3.3 GHz. That is 1.9× today's transformer time, or 1.7× counting the fast-weight head.

| scenario | params | MACs/row | per-row bound | S cost of weights (0.40 B/param today) |
|---|---|---|---|---|
| today | 9.3 M | about 10 M (6.3 matmul + ≤ 3.1 attention + 0.6 KDA) | 195 µs | 3.74 MB |
| same architecture scaled uniformly ×1.9 | about 18 M | about 19 M | mixed | about 7 MB |
| fixed attention and KDA, all the rest to matmuls at today's 17 MAC/cycle | about 24 M | about 16 M matmul | int8 arenas would need about 22 MB/row, near the L3 bandwidth limit (21 MB/row) | about 9.7 MB |
| matmuls at kernel peak (32 MAC/cycle), packed int4 (0.5 B/param) | about 40–45 M | about 31 M | compute-bound; 21 MB/row L3 stream fits a 32 MB L3 | about 17 MB |
| weights in DRAM (MoE- or table-style) | up to about 9 GiB stored | only about 7 MB/row streamable at 19 GB/s, or about 3.7 k dependent random lines/row at about 100 ns | latency- or bandwidth-bound | per stored param |
| trained online at decode time (no weight bytes in S) | about 4 M, one pass | fwd+bwd ≈ 3× fwd, fp32 at about 10 MAC/cycle effective | compute-bound | 0 |

Total today is about 1e16 operations per decode. The ceiling is about 2.3e16 at 60 % of peak, so at most about 2.5–4.5× today's per-row compute.

Three bounds on the decoder:
- **Rows are sequential.** The compressor can batch rows (×0.76), but the decoder cannot.
- **L3 caps fast weights.** At about 20 MB of hot weights the cache is shared with co-tenants and becomes a timing risk.
- **Shipped weights cost about 3.2 bits per parameter in S.** Between about 15 and 40 M params, the weight bytes (+2.5 to +12.6 MB vs today) bind before compute does. Weights trained online cost no bytes but are compute-starved at about 4 M params.

**5. Caveats**
- The reference hours come from node224 timings scaled to the leader's published 49.18 h. Memory-bound shares carry 10–30 % error.
- The Zen 3 madd throughput and the L3 share on a c2d VM were not measured anywhere in the repo.
- Bowery suggested an `n4d` instance (Zen 5, which has AVX-512 VNNI). If judging moved there, the int8 throughput would rise more than T does, but nothing official says so.

Sources: `docs/notes/02-l1-harness.md`, `docs/notes/05-transformer-exchange-rate.md` §3, `docs/notes/08-int-kernel.md`, `docs/notes/16-memory-tier.md`, `docs/notes/45-headroom.md`, `docs/community.md` B.1–B.5, `docs/landscape.md` §1.3/§3, `board/slots/{06,15,16,70}*.md`, `board/log.md` (slots 88, 101), `/proj/assert-berzelius/users/x_andaf/hutter-prize-work/upstream/fx2-cmix-T/cpp_infer/{MACHINE.md,REPORT.md}`, `/proj/assert-berzelius/users/x_andaf/hutter-prize-work/upstream/cmix-neif-2.0/src/tf1/opt/qmat_dense.h`.

### scaling
**Scaling evidence: bits/byte on enwik8/9 with no external pretraining**

Conversions: 0.01 bits/token of transformer CE ≈ 0.466 MB of S (pass-through 0.765; docs/notes/39-literature.md). The 10 % target (~9 MB) works out to ≈ 0.19 bits/token of transformer CE, or ~0.714 → ~0.64 bpb overall.

**1. External results (enwik9 unless stated; bpb = bytes·8/1e9)**
- **NNCP, online from scratch on GPU, weights not stored.** v2 112.2 MB, v3 110.0, v3.1 108.4, v3.2 106.63 MB (0.853 bpb, 2.8 days on an RTX 4090). enwik8: 14.92 MB (1.19 bpb). Sources: LTCB, bellard.org/nncp.
- **cmix v21** (CPU, 31 GB RAM): 107.96 MB, 0.864 bpb.
- **Online GPU family, 2022–26:**
  - TRACE 1.51 bpb, OREO 1.41, PAC 1.34, FADE 1.27, EDPC 1.24.
  - OmniZip (RWKV-7 + MoE): 4.8 M params 1.370, 38 M 1.009, 152 M 0.980 bpb.
  - A ~32× step in size (4.8 M → 152 M) buys 0.39 bpb, almost all of it in the first ~8×.
  - Source: docs/notes/41-litreview/nncompress.tsv.
- **Held-out enwik8 (5 MB test set), from scratch:**
  - Transformer-XL: 41 M params 1.06 bpc, 277 M 0.99.
  - Compressive Transformer 0.97, Hourglass (146 M) 0.98.
  - Dynamic evaluation (Krause 2018/2019): mLSTM 1.24 → 1.08 (−13 %), Transformer-XL 0.993 → 0.940 (−5 %). The gain shrinks as the base model gets stronger.
- **"Language Modeling Is Compression" (Delétang 2023):**
  - A 3.2 M transformer trained on enwik8 codes enwik9 at 17.0 % (1.36 bpb).
  - Chinchilla-70B reaches 0.664 bpb, but with weights unpaid and external pretraining. Its weight-adjusted rate is 14,008 %.
  - **The 10 % target (0.64) is below Chinchilla-70B zero-shot.**
- **Pretrained models with unpaid weights:**
  - LLMZip (7 B) 0.71 bpc on 1 MB of text8; ts_zip (RWKV-169M) 1.084; Nacrith 0.939 on enwik8.
  - FineZip ~0.64 bpb on 10 MB of enwik8. In-sample LoRA on 8 B gives only ~8 % relative.
- **LTCB frontier, archive-only scale (Mahoney):**
  - cmix-neif 2.0: 89.35 MB.
  - ex-girlfriend 2.0: 88.98 (−0.4 %, with 24 GB RAM and ~2× the time).
  - cmix-ma77e: 88.76 (pending; gain mainly from retraining and shrinking the transformer).
  - cmix-harbor: 88.14 (pending, −1.4 %).
  - **eternal-sunshine: 87.96 (−1.6 %), not eligible.** It mixes two 453 M-param transformers built at compress/decompress time, which took ~1,364 GPU-h and a 139 h CPU trace on 208 logical CPUs.
  - That is ~100× our parameter count and roughly 500–600× our decode compute (my estimate from those figures), for 1.6 %. It is the strongest evidence that brute scale does not deliver 10 % here.
- **Hutter Prize history:**
  - fx2-cmix-T, the first in-sample transformer, was the single big step: −7.46 %. Earlier steps were 1.0–1.6 % each.
  - Epoch AI: +5 % from 2019 to May 2026, then about +10 more points in June–July 2026.
- **Data-constrained scaling:**
  - Kim et al. 2025 (2509.14786): best weight decay is ~30× the default. An ensemble reaches a lower asymptote, giving 5.17× data efficiency. Distilling into a model 8× smaller keeps 83 % of the ensemble gain.
  - Memorisation capacity is ~3.5–3.6 bits/param (Morris 2025) or ~2 bits/param (Allen-Zhu). With int4 PTQ it drops to 0.7.

**2. Our own measurements**
- **Model size:**
  - β = 0.12–0.17 bits/token per e-fold of parameters. Break-even is β* = 0.146–0.162, because each parameter must earn 7.7–8.5 bits to pay for its two copies. Memorisation earns ≤ ~2 bits/param. **We are at the S-optimal size** (28-size-frontier.md).
  - If weights were free: 2× params ≈ −2.3…−5.4 MB, 1.5× ≈ −1.3…−3.2 (45-headroom.md).
  - +50 % params costs ≈ +7 h of decode time.
- **Rung ladder** (33-scaling-ladder.md, E128): 267 k / 494 k / 966 k params → 1.908 / 1.810 / 1.712 bits/token, i.e. ≈ −0.10 per doubling of N. Epochs at rung scale give −0.02…−0.04 per doubling.
- **Training compute:**
  - Full scale, e60 → e120: −0.0027 in bf16, of which ~20 % survives QAT.
  - Slot 68: ≈ 0.2 MB per doubling of epochs (0.05–0.47). The first doubling costs ≈ 500 A100-h. The award (~0.9 MB) needs ≈ 3,500 A100-h.
  - The QAT gap grows +0.008–0.011 bits/token per doubling, so extra epochs mostly buy memorised detail that int4 drops.
  - **At that rate, 10 % via epochs would take about 45 doublings, which is not possible.**
- **Quantisation:**
  - The int4 rounding loss is 0.069 bits/token ≈ 3.2 MB, a bound that is mostly already co-adapted away.
  - Ternary at equal N: +0.60 bits/token after epoch 1, killed (51-lowbit-wide.md).
  - Mixed precision keeps only 10–13 % of its gain after QAT.
- **Decode compute:**
  - Context models, mixers and SSE together save −2.9 MB over the transformer alone (1.369 → 1.322 bits/B on article text).
  - Spare hours sell at 48–85 KB/h, and ~5 h are spare.
  - In-sample dynamic evaluation: −0.0025 bits/token (07-dyneval.md). The fast-weight head is worth ≈ 0.23 MB.
- **Online / regenerated weights (93-trained-not-shipped.md):**
  - Prequential first-epoch loss is 1.853 vs the shipped 1.2697 bits/row, i.e. +29 MB against 6.94 MB of weights saved.
  - One CPU epoch takes ≥ 48 h.
  - Held-out skill is ~80 % of what the network adds over PPMd, so on paper a free model would be worth ≈ −3.5 MB. Compute kills it by 3–17×.
- **Distillation:** no help in-sample (26-distill.md).

**3. What the evidence says**
- **Returns are log-linear on every axis, at ~0.1–0.17 bits/token per e-fold.** Reaching 0.19 bits/token from model size alone needs ≈ 3.6× parameters at zero byte and time cost. Today those would cost ~+19 MB of S and about +35 h of decode time (extrapolated from +7 h per +50 %).
- **Training compute is the weakest lever** (≈ 0.4 KB per GPU-h), because int4 discards what extra epochs memorise.
- **Decode compute is nearly spent.** The external maximum (eternal-sunshine, ~500–600× compute, ~100× parameters) gives only 1.6 %.
- **No published system trained only on enwik8/9 comes within 10 % of the leader.** The best online neural result, NNCP at 0.853 bpb, is 19 % worse. The only results near 0.64 bpb use external pretraining with unpaid weights.
- **So 10 % needs the effective cost per parameter to change**, not more of the same. Either parameters become nearly free in bytes (regenerated or derived weights, or ≪ 1 bit/param at no loss), or an equivalent of ~3–4× capacity has to come from something that is neither shipped bytes nor decode time.

Sources:
- [Bellard NNCP](https://bellard.org/nncp/)
- [Large Text Compression Benchmark](https://mattmahoney.net/dc/text.html)
- [Pre-training under infinite compute](https://arxiv.org/abs/2509.14786)
- [Epoch AI Hutter Prize data](https://epoch.ai/data/hutter-prize)
- [Nacrith](https://arxiv.org/abs/2602.19626v2)
- [LLMZip](https://arxiv.org/pdf/2306.04050)
- Local notes in /proj/assert-berzelius/users/x_andaf/hutter-prize/docs/notes/: 28-size-frontier.md, 33-scaling-ladder.md, 45-headroom.md, 51-lowbit-wide.md, 68-train-frontier.md, 93-trained-not-shipped.md, 07-dyneval.md, 26-distill.md, 39-literature.md, 41-litreview/nncompress.tsv

### rules
RULES ENVELOPE (sources: docs/rules.md; docs/community.md §B, §D; the prize rules and FAQ pages, fetched over http on 2026-12-24 and saved at /tmp/claude-13222/s/719327403680/scratchpad/web/{rules,faq}.htm; board/slots/12, 70, 77)

**1. What counts in S**
- S = |comp9| + |archive9.exe| + the length of any command-line or compile options.
- Alternative form: |comp9a| + 2×|decomp9| + |archive9.bhm|. The 2× drops to 1× only if comp9a and decomp9 are the same program.
- The Judging Assistant scores the compressor it rebuilds from source and the archive that compressor produces. It does not score the submitted files, and the size of a source zip is not used in place of the executable size.
- Files the program writes while running are not counted. Any helper file must be declared and counted.
- Anything inside the programs counts once per program. The roughly 3.74 MB weight container and about 0.3 MB of program code are paid twice.
- FAQ: "If you need large (word) tables, write a short program that creates them from enwik9 itself."
- FAQ: you may "include only the smallish code and not the millions of trained weight values … provided the NN is trained sequentially or online". This openly endorses training at decode time.

**2. Time**
- Each program, compressor and decompressor separately, must finish in under 70,000/T hours. T is the Geekbench 5.5.1 single-core score of the test machine.
- What is timed is wall clock for the whole process tree in a `--cpus 1` container, starting with a cold page cache.
- Limits seen on real machines:

| Machine | T | Limit |
|---|---:|---:|
| GCP EPYC 7B13 / c2d | 1284–1288 | ≈ 54.5 h |
| Bowery's Ryzen 9 5900X | 1648 | 42.48 h |
| Mahoney's i7-1165G7 under WSL2 | 1499 | ≈ 46.7 h |

- Mahoney on zmix: "would still qualify if it runs fast enough on another machine". So the judging machine is effectively negotiable.
- FAQ: "Compression is harder than decompression … we expect this to happen with smarter compressors." An asymmetric design is explicitly welcome. Both programs get the same limits.

**3. Cores and threads**
- One core, no GPU. Threads and child processes are allowed but share one core, one time budget and one memory limit, so they add no compute.
- FAQ: if PC core counts "creep up into the 100s", they will consider relaxing this.

**4. RAM, disk, scratch**
- The rule says 10 GB. The Assistant enforces 10 GiB (10,737,418,240 B) of peak RSS, summed over the process tree, inside a 16 GiB cgroup with no swap that also holds the page cache.
- Leaders run at 9.75–9.79 GiB and pass. They keep the PPMd model in a sparse page file of about 14 GiB apparent size; only its resident pages count.
- 100 GB of temporary disk is allowed. The network is off and the root filesystem is read-only.

**5. Hardware and instruction sets**
- The rules still name an i7-1165G7 and a Ryzen 7. In practice judging runs on GCP EPYC 7B13 (Zen 3), Bowery's 5900X and Mahoney's i7 under WSL2 (11.8 GB visible).
- All leaders target AVX2+FMA. AVX-512 is not available on Zen 3, so it is unusable.

**6. Language and build**
- Programs must be Windows or Linux x86 executables. C++, Python and assembler are accepted; other languages if easy to verify (zmix is written in Zig).
- Builds must be scripted and offline, on a pinned Ubuntu 20.04, 22.04 or 24.04 image. Link everything statically beyond libstdc++. UPX packing is accepted.
- Build time is not limited, but nothing it computes is free: everything ends up inside the counted binary.

**7. Training and outside data**
- Offline compute (GPU training) is unlimited; its output is paid for in S. The FAQ endorses offline pretraining.
- At run time no outside input is allowed, and "secretly receiving outside information" is forbidden.
- Every leading entry trained on enwik9 only. There is no committee statement on external training text; this project has put it out of scope.
- Training does not need to be bit-reproducible. The weights are treated as build inputs.

**8. What the committee has accepted**
- Offline GPU-trained int4 transformers (fx2, neif 1.0, beehive, neif 2.0).
- Hundreds of context models, PGO-tuned AVX2 builds, sparse page files, and the 10 GiB-vs-10^10 memory reading.
- Article reordering with a residual stored only in the compressor.
- A dictionary of 520 KB built at run time from enwik9 plus a 47 KB hint.
- Rejected: going over time or memory (cmix-views, ex-girlfriend 2.0), even with a better archive.
- No GPU entry and no multithreaded speed-up has ever been accepted.

**9. Award and process**
- Award = 500 k€ × (1 − S/L). An entry must beat the last valid earlier submission by at least 1%; the bar is set by submission time.
- 30-day public comment period. An OSI-licensed source and a write-up of the ideas are required. Rules "may change at any time".

**Degrees of freedom the project may be under-using**
- **A. Weights paid twice (≈ 3.77 MB of comp9, about 40% of the 9 MB target).** The rules allow comp9 to work out from enwik9 whatever the decoder needs and write it only into the archive.
  - The FAQ endorses online training as the way out.
  - Mahoney (15–17 Nov) proposes multi-pass updates on decoded articles.
  - Slots 12, 77, 93 and 95 tried versions of this inside today's time budget and closed them. Slot 77 missed its kill line by 32×.
- **B. Compressor/decompressor asymmetry.** The compressor has its own 54.5 h and sees all of enwik9 up front. Today both sides use about 48–52 h doing mirror-image work. Encoder-side search, fitting and side information are only lightly used.
- **C. Disk: 100 GB allowed, about 14 GB used.** A sparse file's resident pages count as RSS, but disk-backed structures (indexes, caches of decoded text) that are not resident cost only page-cache space inside the 16 GiB cgroup, plus time.
- **D. Choice of judging machine.** The limit is normalised by Geekbench. A cache- or memory-bound decoder may run better than Geekbench predicts on some CPU (large L3), and committee statements allow qualifying on another machine. Slot 70 found no slack on the current machines; other CPUs were not measured.
- **E. Build-time generation.** Compiling is unlimited, but its output is counted bytes, so it only helps with tables that are cheap to describe and costly to compute (no data-derived weights).
- **F. Program bytes (about 0.3 MB, paid twice).** Source zip, UPX and smaller code are fully allowed; slot 76 put the ceiling at 0.15 MB or less.
- **G. External pretraining text.** Not explicitly banned, but untested with the committee and out of scope here. It would only pay if it beats training on enwik9 itself at the same weight bytes.
- **H. Rule-change channels.** Hutter and Mahoney floated a separate prize without compute limits and said they would relax the one-core rule if typical PCs reach hundreds of cores. Neither helps on today's rules.

### assumptions
1. [TOP] **Weights ship inside both programs, so they are paid twice.** The int4 container is 3,744,629 B and BITLSTM is 49 KB. Each is counted twice, about 7.6 MB or 8.1 % of S, which is close to the whole 10 % target (leader README "Result"). The leader's size optimum (0.9–1.0× width, slot 28) and the rule that a parameter must save about 8 bits only hold under this assumption. Load: very high. Dropping it: the weights live only in the archive (comp9 derives them; slot 77 died 32× past its line). Or the weights come from a tiny generator, seed or hypernetwork. Or the weights are coded with a prior conditioned on the data.

2. [TOP] **The transformer is trained offline for about 700 epochs and then frozen.** At decode time only the fast-weight head, the context models (CMs) and SEMCACHE adapt (leader §4.3/§5). Dynamic evaluation of the float parameters came out negative (note 07). Load: high. Dropping it: a prequential, online-learned network whose model bytes cost nothing. A rough budget: one forward is about 2·7e6·4.9e8 ≈ 7e15 FLOP in 26.5 h, so forward plus backward online fits only about 2–3 M parameters for one epoch. A hybrid would ship a small prior and grow capacity online.

3. [TOP] **One causal left-to-right pass over a fixed serialisation.** The order is a rule plus a residual, with the metadata blocks first (leader §4.6). Load: high. Dropping it: a skeleton first (titles, link graph, entity/value tables), then the text conditioned on facts already known from the future. Or non-causal or infilling orders, with multiple passes.

4. [TOP] **Encoder and decoder are symmetric.** The decoder reruns every model, and both take about 49 h (README §1.2). Load: high. Dropping it: the encoder searches expensively (parses, expert choice, templates) and sends cheap hints. The decoder becomes cheaper, and the freed hours buy model.

5. [TOP] **Every token gets the same compute.** Each of the 487 M positions gets a full 16-layer forward, 26.5 h in total (note 02). Adaptive depth only skips mixer work. Load: high. Dropping it: a cheap model on easy tokens and a much larger model only on hard ones. Caveat: the binding cost is weight bytes, not FLOPs (slots 25/56: hours sell for ≤ 40 KB/h).

6. [TOP] **Knowledge lives only as dense network weights.** Round 4 found the bits sit in novel names, values and word choice, which only transformer training moves (README item 3; slots 84/87). Load: very high. Dropping it: a structured fact store (entity → attributes, link graph) coded once and used at every mention. Or a symbolic/neural split where the network handles syntax.

7. [TOP] **Documents are independent inside the transformer.** The state resets per article and softmax attention sees 2048 bytes (note 07 §1, leader §4.3). Cross-document memory exists only via PPMd, SEMCACHE and the weights. Load: medium-high. Dropping it: state carried across the whole stream, or retrieval of linked or related articles into the context.

8. [TOP] **The transformer is trained alone on cross-entropy (CE) and mixed afterwards.** Only 0.51–0.77 of a CE gain reaches the coder (notes 40, 46). Load: medium. Dropping it: train for complementarity with the CM stack (boosting on residuals), or end-to-end through a differentiable mixer (slot 47's single attempt failed).

9. **Hundreds of CMs are mixed with the transformer.** The CPU stack is worth only −3.4 % (about 2.9 MB) for about 23 h, roughly 126 KB/h (note 45). Load: medium. Dropping it: transformer-only, with those hours reinvested.

10. **The weight budget is fixed at about 7 M parameters (d192, 16 layers).** Load: high, but it depends on items 1–2. Dropping it: re-optimise size once item 1 or 2 changes.

11. **One model serves all content.** Prose is 61 % of the bits and links 19 % (note 45). Load: medium. Dropping it: per-class experts or routing (mixture of experts, MoE) costs bytes but not time.

12. **Tokens are bytes after a hand-built word dictionary (208 symbols).** Load: medium. Larger units lost at equal parameters (slot 34). Dropping it: tokenisation co-designed with a new model family.

13. **Probabilities are built bit by bit with logistic mixing (8 binary decisions per byte).** Load: medium. Dropping it: direct multi-symbol coding, which frees CM time.

14. **Weights are scalar int4 with quantisation-aware training (QAT).** The rounding gap is 3.2 MB (note 45). Codebooks, lattice, trellis, mixed precision and bits-back all died (notes 46/48). Load: high. Dropping it: generated or procedural weights, or variational/MDL weight coding.

15. **The weights are stored as a literal vector, independent of the data.** Load: medium. Dropping it: code the weights with a prior the data or a smaller net defines.

16. **Preprocessing is hand-written reversible rules** (census, a/an, title repeats, dictionary; leader §4.2/§4.4). Load: medium. Dropping it: automatic grammar or template induction across all bot-written families. Census pages went from 79.1 to 21.7+9.3 MB of stream.

17. **There is no side information beyond the metadata, order and hints.** Load: medium. Dropping it: two-part MDL codes with latent variables (topic, template, entity set) recovered by bits-back. Per-document steering gave ≤ 30 KB (note 17).

18. **Decoding is single-core and single-threaded.** Load: hard constraint. The judge's container has one CPU; the grounding brief should confirm this.

19. **Memory is capped at 10 GiB, split PPMd ≤ 4 GiB and SEMCACHE 2.2 GB** (leader §4.8). Load: medium. Dropping it: memory goes to whole-prefix indexes (suffix arrays) instead.

20. **Inference must be bit-exact and deterministic** (integer kernels, fixed reduction order; leader §1.7). Load: medium. Dropping it: models built for lookup-table or integer inference.

21. **The training data is enwik9 only, in-sample.** Load: high, and fixed by the project.

22. **The time split is hand-allocated:** transformer 26.5 h, text CMs 12.9 h, rest about 10 h (note 02). Load: medium. Dropping it: allocate time by marginal value per content class.

23. **The training recipe is inherited from beehive and never ablated on this stream** (leader §4.3: "never measured"). Load: medium. Dropping it: a from-scratch architecture search, which costs about 500–700 A100-h per model.

24. **Metadata blocks are coded by typed models.** They take 3.74 + 9.3 MB of stream (leader §4.2/§4.7). Load: low to medium.

25. **The article order is near its bound** (slot 30). The leader's order is worth about 1 MB versus random. Load: low. Dropping it: an order chosen jointly with the model (clusters, curriculum).

26. **The XML is reproduced verbatim.** Bytes fixed by markup cost only about 4 KB (note 45). Load: low, and nothing is left to break.

27. **The cache is filled from decoded bytes only** (SEMCACHE, worth about 730 KB). Load: medium. Dropping it: the encoder curates or prunes cache entries with a few hint bits.

28. **BITLSTM is trained offline per stream part, with no backward pass** (leader §4.5). Load: low.

29. **CE converts to S at 0.765 × 487 M / 8 bytes per bit/token** (0.01 bits/token ≈ 0.47 MB). Load: high as the evaluation yardstick. A new architecture may have a different factor and needs one real coder run.

30. **The program code is small and packed** (395 KB). Load: low; the most it could save is about 0.4 MB.