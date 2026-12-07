# Hutter Prize: state of the contest as discussed by the community and committee

Compiled 2026-11-18 from pages fetched that day. Window covered: July to 18 November 2026.
Everything below is something I read on the cited page unless it is marked **(inference)** or **(computed)**.
The situation changes weekly; every claim carries the date of the source statement.

Sources actually read:

- Hutter Prize Google Group, all 22 threads with activity from 27 Jun to 17 Nov 2026 (full text, fetched directly) [GG]
- Judging Assistant repo at commit `4f4a9a1a` (1 Nov 2026): README, ENTRANT_INSTRUCTIONS.md, RELAXATION.md, and the shell/C sources that compute limits [JA]
- Rules [RULES], FAQ [FAQ] and prize front page [PRIZE] (plain http, fetched 18 Nov 2026)
- LTCB page, "Last update: Nov. 17, 2026" [LTCB]
- READMEs of cmix-neif-1.0, cmix-neif-2.0, cmix-neif-beehive, fx2-cmix-transformer, ex-girlfriend, plus four work-in-progress repos found by GitHub search

**Not read: the encode.su thread.** See "Could not access" at the end. This is the largest gap in this briefing,
because the committee itself points entrants to that thread for discussion [GG-updates].

---

## A. Verification queue and the number to beat

### A.1 How the queue works (committee statements)

- **Order is by submission timestamp, and the bar is the last earlier entry that ends up valid.** Jim Bowery, 24 Aug 2026:
  "The timestamp of submission for judging determines the benchmark it must beat by 1%." Entries timestamped after
  pending ones must beat "the last of them by 1%", where the timestamp is "when these entries were submitted, not the
  timestamp of when they were awarded" [GG-record].
- Rules text: "Contributions are dealt with in the order of their submission"; a miss of the 1% criterion leaves L
  unchanged; "If an author breaks his own record within 30 days, the older submission is regarded as withdrawn" [RULES].
- Each award in a stack is measured against the entry before it: "Each improvement is measured against the record set
  by the entry before it" (press release, 30 Sep 2026) [GG-press].
- An entry that fails on the committee's machine can still qualify elsewhere. Matt Mahoney, 18 Oct 2026, on zmix:
  "In my tests, zmix decompression was over the time limit. It would still qualify if it runs fast enough on another
  machine" [GG-press].
- Entries below 1% are not evaluated for the prize. Mahoney, 9 Nov 2026: "We only evaluate submissions that improve on
  the current leader by at least 1%" [GG-rhodium]. They are listed on LTCB from the author's own numbers [GG-wolf].
- Anyone may test pending entries and report to the list [GG-beehive], [GG-neif2].
- The threshold as coded in the Judging Assistant is `int(record * 0.99)`, eligible if `total_bytes <= threshold`
  (`qualify-archive.sh`, `judging_assistance.sh`). The default `record_size` constant in the script is stale
  (110,793,128) and must be passed with `--record-size` [JA-qualify].

### A.2 Entries, in submission order

S = compressor + archive + argument bytes. Status is as of the most recent statement I found.

| Submitted | Entry (author) | S | Status | Source |
|---|---|---:|---|---|
| 26 Jun | cmix-lex (Marcouch & Orav) | 109,671,639 | Awarded 30 Sep, 1.01% | [PRIZE], [GG-lex] |
| 19 Jul | cmix-obias (Freelan) | 108,521,870 | Awarded 30 Sep, 1.05% | [PRIZE] |
| 24 Jul | fx2-cmix-transformer (Ivanov) | 100,424,672 | Awarded 30 Sep, 7.46%. **Official L** | [PRIZE], [LTCB] |
| 27 Jul | forge-cmix (Nesner) | 109,542,081 | Listed as under consideration 31 Aug; not among the three awards | [GG-backlog], [GG-press] |
| 28 Jul | fx-deepmix (Yttredal) | 108,286,527 | Same | [GG-backlog], [GG-press] |
| 12 Sep | rata-cmix 1.0.0 | archive 96,849,689 + comp 3,369,432 | "not a Hutter prize candidate" | [LTCB] |
| 14 Sep | zmix 1.0 (Byrne) | 99,312,424 | Pending. Decompression over time on Mahoney's machine (318,947 s); "eligible due to being submitted earlier but tests are pending" (Mahoney, 3 Dec); Bowery re-judging on a Ryzen machine (2 Dec) | [GG-press], [GG-new], [LTCB] |
| 15-28 Sep | cmix-neif-pre, pre2, pre3, pre3f (Wölk) | 99,125,735 to 97,261,675 | Decompression over time; "the earlier 'pre' versions were withdrawn" | [GG-press], [LTCB] |
| 16 Sep | fractal-zip (Brooks) | 101,453,961 | Not eligible | [LTCB] |
| 27 Sep | cmix-lex-transformer lexth11c (Patel) | 99,313,750 | Pending; "eligible only if compression passes and zmix, pre2, and pre3 all fail" | [GG-press], [GG-beehive] |
| 5 Oct | **cmix-neif 1.0** (Wölk) | 95,914,051 | "passed all our tests" (Mahoney, 18 Oct). No award announcement found by 18 Nov | [GG-press], [GG-new] |
| 10 Oct | fx2-cmix-t-ft8 (Mejuto) | 100,367,271 | Not eligible (under 1%) | [LTCB] |
| 13 Oct | makimono 1.0 (Sklyarenko) | 99,788,850 | Not eligible | [LTCB] |
| 14 Oct | ex-girlfriend 1.0 (Landay) | archive 91,778,237 + comp 3,995,122 | Not eligible; README says it targets LTCB only | [LTCB], [R-exg] |
| 22 Oct | cmix-wolf P13 (Müller) | 95,877,500 | Under 1% (0.038% below neif 1.0); benchmark only | [GG-wolf] |
| 23 Oct | **cmix-neif-beehive** (Malinovskii) | 94,705,591 | Pending, in comment period. Bowery, 2 Nov: "passes all criteria in my judgement". LTCB shows a 47:10:06 run on Bowery's machine marked "(pass)" | [GG-beehive], [GG-research], [LTCB] |
| 27 Oct | cmix-wolf P14 (Müller) | 94,677,221 | 0.030% below beehive. "It would be eligible only if cmix-neif-beehive fails" (Mahoney, 28 Oct) | [GG-wolf] |
| 28 Oct | cmix-views 1.0 (Zhao) | archive 90,515,901 | "not a submission because it exceeds time and memory limits" (58 h, 14.0 GiB) | [LTCB], [GG-views] |
| 30 Oct | **cmix-neif 2.0** (Wölk) | 93,388,956 | **Passed the committee's tests; open for public comment** (Mahoney, 3 Dec: cloud-instance runs "within time limits"; "any future submissions will most likely need to improve on that by 1%"). Bowery, 1 Dec: "passes on my system" | [GG-neif2], [GG-new], [GG-dec3] |
| 9 Nov | "Rhodium" (Kuhnert) | no size claimed, private repo | Turned away by Mahoney | [GG-rhodium] |
| 18 Nov | ex-girlfriend 2.0 (Landay) | 93,040,255 | "not a Hutter prize candidate": over time and memory (94.6 h, 24.3 GiB), and under 1% | [LTCB] |
| 28 Nov | fx2-cmix-t2 (Sejdelin) | 99,264,982 | "a Hutter prize submission (not elibible)" [sic] | [LTCB] |

Notes on the table:

- **Checked 2026-12-07.** No entry better than cmix-neif 2.0 has been announced on the forum (to 3 Dec) or on LTCB (last update 29 Nov). The other LTCB additions from 20–29 Nov (enwik9-ft8-repack 0.2.0, enwik9-mcm-reading-order, enwik9-word-ppmd, fot 1.0, aceapex 2.6.4) are not Hutter candidates and are far behind (≥ 96.9 MB archives). The prize site's TLS certificate had expired, so its front page was not read.

- Wölk submitted 2.0 as an addition, not a replacement, arguing the 30-day self-withdrawal rule does not apply because
  beehive came in between [GG-neif2]. LTCB agrees: "Both 1.0 and 2.0 are valid Hutter prize submissions" [LTCB].
- The stack is therefore fx2 (L) → possibly zmix (1.11% **(computed)**) → neif 1.0 → beehive (1.26%) → neif 2.0
  (1.39%). Percentages for the last two are the authors' own [GG-beehive], [GG-neif2].
- Mahoney's timetable: away until 13 Nov [GG-beehive]; on 31 Oct he said he would "begin testing in about 2 weeks"
  [GG-neif2]; on 14 Nov, neif 1.0, 2.0, beehive and zmix were "probably eligible for prizes, pending further testing
  and comment" [GG-new].
- The official front page still shows fx2-cmix-T as the record and a target of "<99'420'425" [PRIZE]. It lags the
  queue by three pending entries.

### A.3 The number to beat today **(computed from the rule in A.1)**

| If the last valid earlier entry is | its S | a new entry needs S ≤ |
|---|---:|---:|
| cmix-neif 2.0 (most likely case) | 93,388,956 | **92,455,066** |
| cmix-neif-beehive (if 2.0 fails testing) | 94,705,591 | 93,758,535 |
| cmix-neif 1.0 (if both fail) | 95,914,051 | 94,954,910 |

The margin is 933,890 bytes below cmix-neif 2.0. A new entry is queued behind 2.0 regardless of when 2.0 is tested,
because the bar is set by submission time [GG-record]. 2.0 has not yet been run by a committee member [GG-new]; its
numbers are the author's, measured with the Judging Assistant on a Google Cloud c2d-highcpu-8 [GG-neif2].

### A.4 Anything newer than cmix-neif 2.0?

Nothing newer has been announced on the Google Group or LTCB as of 17-18 Nov [GG-list], [LTCB]. Mahoney on 31 Oct:
"There have been no eligible submissions since cmix-neif beehive" [GG-neif2]. Unannounced work visible on GitHub
(author claims, none verified by anyone else that I could find):

- **`OleksandrDreval/cmix-neif-3.1`** (created 5 Nov, last push 14 Nov). README title calls it a "Hutter Prize entry".
  It claims a "projected" S = **90,969,263**, which is 2,419,693 below neif 2.0, almost all from recoding the
  transformer weight container from 3,744,629 to 2,535,202 bytes per copy. It also claims peak RSS of about 3.34 GiB
  and 12-13% faster coding on "representative slices". The figure is labelled "projected" by its author and the repo
  has no release assets. The projection equals the 2.0 total minus the savings in weights and code **(computed)**, so
  it assumes the coded payload does not grow even though the weights were changed lossily ("qat-snap"). I found no
  report of a full enwik9 round trip in the README or CHANGES.md keyword hits [R-neif31]. Compare Lanning's
  measurement in C.4 that lossy weight changes cost payload. **If this were submitted first and held up, the bar would
  move to 90,059,570 (computed).** Treat it as the main timing risk, and as unproven.
- `thomas-lanning/cmix-neif-2.0` (fork, pushed 18 Nov): lossless rANS recoding of weights, S 93,363,825 claimed
  (25,131 saved); README says "A prize score still requires a fresh full archive and a clean 1 GB round trip" [R-lanning].
- `Ehsan-Jahanbakhsh/cmix-neif-2.0` (fork, pushed 18 Nov): replaces the byte model with a "Recursive Refiner";
  pilot stage only [R-ehsan].
- `mulmlord/hutter-prize-experiments` (11-12 Nov): fine-tuning experiments on neif 1.0, tens of KB so far [R-mulmlord].
- `majax7714/sub100mil` (5-11 Nov): built on fx2-cmix-transformer; first full run S 100,800,236, about 99.62M
  estimated. Still measured against the old L [R-sub100].
- Kaido Orav released fx3-cmix without submitting it (quoted by Gotthardt, 23 Oct) [GG-press]; LTCB added fx3-cmix on 5 Oct [LTCB].

---

## B. Operational rules as applied

### B.1 Time

- Rule: each program under 70,000/T hours, T = Geekbench 5 score of the machine, no GPU [RULES].
- In the Judging Assistant: Geekbench **5.5.1**, **single-core** score, run inside the same container image as the
  entry; limit `int(70000*3600/T)` seconds **per executable** (compression and decompression each) [JA-readme],
  [JA-qualify], [JA-bench].
- What is timed is **wall-clock** time (GNU `time` elapsed) of the whole process tree inside a `--cpus 1` container,
  starting with a cold page cache for the input (`sync`, `drop_caches=3`, verified with `mincore`) [JA-readme],
  [JA-run], [JA-relax].
- Exceeding the limit records `FAIL_TIME` but the run is allowed to finish [JA-readme].
- Limits seen in practice: T=1284 → 54.52 h (Wölk's c2d-highcpu-8) [GG-neif2]; T=1292 → 54.18 h (EPYC 7R13 on AWS)
  [GG-beehive]; T=1648 → 42.48 h (cmix-lex judging [GG-lex]; 1648 is Bowery's Ryzen 9 5900X per [LTCB]).
- The leaders use 90-96% of the limit: neif 2.0 49.18 h / 49.3 h of 54.52 h [GG-neif2]; beehive 52.14 h / 50.96 h of
  54.18 h [GG-beehive].

### B.2 Test machines in use (not the ones in the rules text)

The rules still name a Lenovo i7-1165G7 (T≈1427) and a Ryzen 7 (T=1310) "as of 2021" [RULES]. Machines recorded on
LTCB for 2026 committee tests:

- Mahoney: Lenovo Core i7-1165G7, 16 GB, Windows 11 with **11.8 GB under WSL2**, Geekbench 5 = 1499 (note 106) [LTCB].
  Entries that page a PPM model to disk run very slowly there: fx2-cmix-transformer took about 8 days "because only
  12 GB are available to Linux under WSL2" [LTCB]; neif 1.0 took 82.87 h there and then 48.99 h / 49.16 h on Bowery's
  cloud machine (note 122) [LTCB].
- Bowery: Ryzen 9 5900X, 64 GB, Ubuntu 22.04, Geekbench 5 = 1648 (note 108); and a Google Cloud AMD EPYC 7B13, 15.61 GB,
  Ubuntu 24.04, Geekbench 5 = 1288 (note 122) [LTCB].
- Bowery's advice (24 Aug): "Test on a completely specified cloud instance", example `n4d-highmem-2`, Ubuntu 20.04
  [GG-record]. The cloud launcher's default machine type is `t2d-standard-8` [JA-readme].
- Müller called c2d-highcpu-8 (EPYC 7B13) "the standard judging reference machine of the entry this forks from"
  [GG-wolf]. That is an entrant's wording, not the committee's.

### B.3 Memory

- Rule: "at most 10GB RAM" [RULES]. FAQ: "16GB RAM for the whole system (10GB working RAM)" [FAQ].
- Judging Assistant: container cgroup fixed at **16 GiB, no swap**; formal limit **10 GiB = 10,737,418,240 bytes**
  of peak RSS [JA-limits].
- Peak RSS is "the greater of GNU `time`'s per-process peak and a trusted monitor's sampled aggregate RSS across
  concurrent descendant processes"; exceeding it kills the tree [JA-readme]. The monitor sums the `resident` field of
  `/proc/<pid>/statm` over the tree [JA-exec]. **(inference from Linux semantics, not stated in the docs:** that field
  includes resident file-backed mmap pages, so an mmap'd file counts while its pages are resident.)
- Page cache is not counted as RSS, but it lives inside the 16 GiB cgroup: "Filesystem cache is part of the fixed
  16 GiB execution environment"; the cgroup peak "includes filesystem cache" and is kept as evidence only [JA-readme].
- Binary vs decimal: entries at 9.75 GiB (10.47 × 10^9 bytes) are being accepted. Beehive states this openly and
  Bowery judged it to pass [R-beehive], [GG-research].
- Common trick: the PPMd model lives in a sparse page file (about 14 GiB apparent) so RSS stays under 10 GiB
  [R-neif2], [LTCB].

### B.4 Disk, network, isolation

- 100 GB temporary disk, sampled allocated bytes; violation terminates [JA-readme], [JA-qualify].
- Every run is a fresh Docker container with `--network none`, read-only root, UID 65532, no capabilities. The working
  directory holds only the executable, its argument file and its declared input. `enwik9` is visible only to the
  compressor [JA-entrant].
- Filesystem access is limited to the working directory, procfs, runtime libraries, `/bin/sh` and `/dev/null`
  [JA-entrant]. Note neif 2.0 says it writes `tmpfile()` files to `/tmp` [R-neif2]; I did not check how the
  Assistant handles that.
- Child processes and unpacking an executable at run time are allowed under the default `process-tree` policy; the
  whole tree shares one core, one time allowance and one memory limit [JA-relax].

### B.5 Instruction sets

- No committee rule on instruction sets found. The rules say only "Windows or Linux (x86 32bit or 64bit) executables" [RULES].
- All leading entries require **AVX2 + FMA (`x86-64-v3`)**, single code path, no CPUID dispatch [R-neif2],
  [R-beehive], [R-exg]. Ivanov's writeup: "Both test machines in the official Hutter Prize rules support it" [R-fx2w].
- fx2-cmix-transformer segfaulted on the Intel i7-1165G7 and was fixed on 21 Aug; its writeup has a section on
  "Instructions That Behave Differently on Different CPUs" [LTCB], [R-fx2w].
- Bowery, 23 Oct, conceded that the GPU-trained transformer "does raise the question of whether the vector instructions
  should be permitted" and then argued for keeping the current approach [GG-press]. No proposal followed.
- AVX-512: no statement found anywhere. **(inference:** the committee's EPYC 7B13 machines are Zen 3, which has no
  AVX-512, so an AVX-512-only binary would not run on the machine now used to pass entries.)

### B.6 Languages, toolchains, build

- Rules: "C++, Python, and Assembler are accepted", others if easy to compile and verify [RULES]. zmix is written in Zig [LTCB].
- Bowery, 5 Aug: build procedures must be scripts that work; manual steps are no longer acceptable; anything needing
  root must be separated from the build script [GG-build].
- Judging Assistant contract: `install.sh` (root + network, dependencies only, no source tree) then `build.sh`
  (offline, UID 65532, source mounted read-only at `/entry`, outputs written to `/work`). Supported userspaces:
  `ubuntu-20.04`, `ubuntu-22.04`, `ubuntu-24.04`, digest-pinned [JA-entrant], [JA-readme].
- Shared libraries: Mahoney, 8-9 Jul: do not depend on libraries outside a normal distribution; statically link
  anything beyond the C++ standard library; he would accept libxml2 but "don't make it too hard to use" [GG-stdlib].
- UPX-packed executables are accepted (`upx`, `upx-overlay` formats, pinned UPX 5.1.1) [JA-entrant].

### B.7 What counts in S

- Rules: `S = length(comp9.exe/zip) + length(archive9.exe)`; "If command-line options for execution or compilation are
  necessary, their length is added to S" [RULES].
- Judging Assistant: `S = bytes(COMPRESSOR) + bytes(generated ARCHIVE) + bytes(COMPRESSOR_ARGUMENTS)`, using the
  **rebuilt** compressor and the archive **it generates**, not the submitted one [JA-readme], [JA-relax].
- The source package size is not substituted for the executable size in automated scoring [JA-relax].
- Argument bytes are the size of the args file (one argument per LF-terminated line). Beehive counted 19 bytes for
  `-e enwik9 archive9`; neif 2.0 takes no arguments and counts 0 [GG-beehive], [GG-neif2].
- Compilation-option accounting "remains subject to human review" [JA-readme]. I found no entry that was charged for
  build flags.
- Files generated at run time are not counted again; any independently supplied helper file must be declared and
  counted [JA-relax].
- Separate-decompressor form: `S = C + 2×D + A + args`, multiplier 1 only if compressor and decompressor are
  byte-identical [RULES], [JA-relax].
- Consequence everyone notes: model weights sit in both `comp9` and `archive9`, so they count twice [GG-explosion], [R-neif2].
- Mahoney, 9 Jul: a compressor may contain precomputed tables; it all counts in its size [GG-assume].

### B.8 Reproducibility

- The Assistant rebuilds from source, compresses, and then decompresses and verifies; in full mode it also runs the
  submitted archive [JA-readme]. So the build must work offline in the pinned image, and compression must be
  deterministic enough that the generated archive decodes.
- I found **no written requirement that the rebuilt binary be byte-identical** to the submitted one. In practice the
  leaders pin the toolchain (clang 18.1.3 from an Ubuntu archive snapshot), ship the PGO profile, and state that the
  build reproduces `comp9` byte for byte [R-neif2], [R-beehive], [GG-wolf].
- **Training is not required to be bit-reproducible.** Neif 2.0: "The bits of the GPU stages depend on the order of
  reductions, the number of cards and the library versions. The weight container and the weights of BITLSTM are
  therefore inputs to the build, like the dictionary" [R-neif2]. Beehive: "the GPU stages reproduce the recipe, not
  bit-identical bytes" [R-beehive]. Both ship training code, configs and logs; beehive was judged to pass
  [GG-research]. The 210 GB training package and checkpoints are not shipped [R-neif2].
- Cross-machine float determinism is the entrant's problem; neif 2.0 documents its measures (own math functions, fixed
  FP flags, one thread) and warns about glibc `log1p`/`log2` differences [R-neif2].

### B.9 Documentation and licence

- Required: well-documented source under an OSI licence, plus "a document explaining the (algorithmic) ideas", before
  money is paid [RULES]. FAQ preference order: Unlicense, MIT, Apache, Mozilla, GNU; all acceptable [FAQ].
- All current leaders are GPL-3.0 because they descend from cmix [R-neif2], [R-beehive].
- Forking is legally fine but credit is judged separately. In the cmix-lex dispute Bowery wrote that the question "is
  also about algorithmic contribution", and Hutter and Mahoney leaned to a 50-50 split [GG-lex]. Multi-author entries
  must state the split [RULES].
- Human judges still review "licensing, attribution, algorithm disclosure, source correspondence, platform eligibility,
  and the spirit of the Prize" [JA-entrant].

---

## C. What participants are working on, headroom, and failed ideas

### C.1 Stated next steps

- **Wölk (neif 2.0 README, 30 Oct), not yet done:** re-sizing the transformer for the new stream form (not measured);
  feeding SEMCACHE's distribution into the transformer (not measured); 48-cell BITLSTM (about -11 KB of S);
  attention window above 2048 (about -13 KB at 39% of a run for +5.5% instructions) [R-neif2].
- **Wölk, 16 Nov:** the compressor's copy of the weights "can probably be saved in part, if the compressor derives
  more of the model itself and passes the result on only to the decompressor, or if more of the learning happens
  online (although it seems hard to find algorithms that stay within the time limits)" [GG-explosion].
- **Mahoney, 15-17 Nov:** proposes updating the transformer on decoded text during decompression ("decode one article
  at a time into a context window and use it to update the weights in multiple training passes"), which would remove
  "the 3-4 MB penalty for storing the weights" [GG-explosion].
- **Bowery, 25-29 Oct:** conjectures the transformers "are approximating a grammar parser" and asks contestants with
  "more brains than money" to find the symbolic equivalent; recommends an MDL-loss paper (Abudy et al.) [GG-mdl].
  Gotthardt replied that zmix and beehive already train with a size term in the loss, and that hand-written linguistic
  models in fxcm were beaten by adding a 6M-parameter transformer [GG-mdl].
- **Dreval (cmix-neif-3.1):** better entropy coding and rate-distortion snapping of the existing weights, no
  retraining; see A.4 [R-neif31].
- **mulmlord (11-12 Nov):** a word-rate hierarchical transformer, with most layers run once per word, to free time.
  Prototype only [R-mulmlord].

### C.2 Headroom estimates

- Mahoney: "I believe that 75 MB is possible if hardware limits are removed" (15 Nov); below 75 MB "with unlimited
  hardware" (17 Nov) [GG-explosion]. These are not estimates for the prize limits.
- Mahoney on the two lineages: both "use offline training by multiple passes of back propagation (8-10 GPU days)
  quantizing 6-8M weights to 4 bits"; cmix lineage 12 layers, nncp/DNA4 lineage 5 layers and about 100 MB but far
  faster [GG-explosion].
- mulmlord's survey (11 Nov, one individual's view): "No single published idea has an evidence-backed path to -959 KB
  that fits the current time, byte and GPU budgets"; the base "sits near a local optimum"; the 1% bar is "possible but
  not likely without the large bet". "The time limit, not the weights, is the binding constraint" [R-mulmlord-survey],
  [R-mulmlord].
- Rule of thumb from the same author: 1% of transformer cross-entropy is worth about 700 KB of archive, diluted by a
  factor of 0.55-0.81 through the mixer [R-mulmlord], [R-mulmlord-survey].
- Recent step sizes for calibration: beehive got 1.26% from a new architecture and quantization; neif 2.0 got 1.39%,
  of which SEMCACHE gave about 730 KB and the census transform cut those pages from 79.1 MB to 21.7 MB of the coder
  stream [GG-beehive], [GG-neif2].

### C.3 Compute spent by the leaders

- fx2-cmix-transformer: 6M parameters, 8 RTX 5090 for 26 h (final run only), 592 epochs [LTCB], [GG-press], [R-fx2w].
- cmix-neif 1.0: about 2,800 GPU hours, 35,000 CPU core hours, about 200 ideas measured, more than 10,000 test runs,
  compute worth about €4,000 [R-neif1].
- cmix-neif-beehive: final training about 40 h on 8 GPUs from random initialisation [R-beehive].
- cmix-neif 2.0: about 2,000 GPU hours and 13,000 CPU core hours in 24 days, about €1,500 [R-neif2].
- fx2-cmix-t-ft8: 8 more epochs on a rented GPU for about $20; S 100,367,271, which is 57,401 below the record
  **(computed)**, not eligible [LTCB].

### C.4 Ideas reported as failed or not worth it

- Bit widths other than 4 for weights: "higher didn't decrease loss enough to justify the increased size of the weights
  and lower increased the loss too much" (Ivanov) [R-fx2w].
- Online fast weights / dynamic evaluation: ex-girlfriend gained 135,106 bytes of archive over neif 1.0 and is listed
  as not eligible, with 10,204 MB memory and 220,071 s / 241,636 s on the author's machine [R-exg], [LTCB];
  mulmlord's reading of the fast-weights part is -46 KB for +12.9% time [R-mulmlord-survey].
- cmix-views stacked more online predictors on beehive: 248 KB gain but 58 h and 14 GiB [GG-views], [LTCB].
- Small online byte LSTM beside the transformer: removed in beehive and neif 2.0; costs about 6 KB, frees about 7%
  of instructions [R-beehive], [R-neif2].
- Online learning in BITLSTM: replaced by frozen offline-trained weights in neif 2.0, "so the program has no backward
  pass" [GG-neif2].
- Longer training at the same schedule: 16+4 epochs instead of 8+2 gave no gain [R-mulmlord].
- Stronger lossless coding of int4 weights: "no headroom: the weight coder already sits at the order-0 bound"
  (mulmlord on neif 1.0) [R-mulmlord]. Dreval's 3.1 claim of -1.2 MB per copy on 2.0 contradicts this in spirit; it
  uses lossy snapping as well and is unverified [R-neif31].
- Lanning: a lossy weight change that saved 610 bytes of weights cost 13,867 bytes of payload; a head-level estimate
  predicted -76 bytes where the real coder gave +86 [R-lanning]. Proxy metrics mislead.
- sub100mil's no-go list on the fx2 base: retrieval / kNN on hidden states (-138 B on 10 MB), in-article token cache,
  link-target candidate sets, encoder-side per-block LR selection, alternative article orders, 25 "cross-domain"
  mechanisms, calibration variants [R-sub100-attic].
- mulmlord's rejected list: Mamba/RWKV/xLSTM in place of the KDA layers, mixture of experts, ternary weights with
  more parameters, post-hoc vector quantization, kNN datastore (RAM), pretrained LLMs as compressors (weights paid
  twice), JEPA-style objectives [R-mulmlord-survey].
- Prefetch tuning in beehive: 6 KB distance gave -4 to -6% engine time; nibble-packed dense weights and other variants
  were neutral or slower [R-beehive].
- Simple dictionary replacement and BPE hurt strong models; semantic word codes help (Gotthardt, 29 Oct, with an
  enwik8 table) [GG-mdl].
- BWT family: best known is 157 MB (Mahoney, 15 Jul) [GG-bwt].

---

## D. Rule-change discussion and controversies relevant to a pretrained transformer

- **Offline GPU pretraining is currently endorsed, not merely tolerated.** The FAQ now says: "Pre-trained medium-sized
  Transformers are fast enough by externalizing the high compute demand while still being small enough to be
  competitive", citing fx2-cmix-transformer [FAQ]. One such entry has been paid (fx2-cmix-transformer) [PRIZE], one
  "passed all our tests" (neif 1.0) [GG-press], and one "passes all criteria" in Bowery's judgement (beehive)
  [GG-research].
- **The main public objection** came from Zoltán Gotthardt (23 and 25 Oct): most of 2026's gain "was produced outside
  [the single-core limit], on GPUs"; leading entries "need resources most individuals don't have"; Kaido Orav declined
  to submit fx3-cmix because he has "no way to tune transformer". He asked for corrections to the press release, not a
  rule change, and wrote that "the questions about the rules deserve their own discussion, and I'd come back to those
  in a separate thread" [GG-press]. **No such thread exists as of 18 Nov** [GG-list].
- **Committee response:** Bowery declined the two substantive corrections "for reasons that will have to remain a
  disagreement" and defended offline training as "pointing the way" [GG-press]. Mahoney: "the Hutter prize is doing
  what it was designed to do" [GG-press]. On 2 Nov Bowery listed three ways to engage with "the meaning of offline
  trained compressor weights": submit winning entries, join his research program, or "take your arguments up with
  funding sources for a new prize", adding "Social capital costs rise with argument surface, increasingly with abuse of
  LLM technology" [GG-research].
- **No rule change on pretraining, weight counting or time limits has been proposed by a committee member** in anything
  I read. Mahoney and Bowery mention a hypothetical separate prize without compute limits [GG-explosion]. The rules
  retain "Rules may change at any time without notice" [RULES].
- **Pretraining on data other than enwik9: no committee statement found either way.** What I did find:
  - Rules: programs "must run without input from other sources (files, network, dictionaries, etc.)" and decompressors
    "(secretely) receiving any kind of 'outside' information are forbidden" [RULES]. Both concern run time.
  - FAQ: "If you need large (word) tables, write a short program that creates them from enwik9 itself"; hand-crafted
    tables are discouraged by double counting, not banned [FAQ].
  - Every leading entry states it trained on enwik9 only. Neif 2.0: "no other external corpus, pre-trained weights or
    tokenizer entered the training" [R-neif2]. Nobody has tested the boundary.
  - Bowery's view that small double-counted weights are "the most generalizable model" of Wikipedia [GG-press] suggests
    he cares what the weights encode. **Ask the committee before relying on external data.**
- **The Judging Assistant is not a rule.** Bowery, 27 Aug: "Is this a new rule? No. This is an alpha test of a tool.
  Will it become a new rule? Probably not in its present form if at all." Compliance buys speed: priority "not in terms
  of ultimate judgement but perhaps in terms of the timeliness" [GG-ja].
- **Build-script tightening (5 Aug)** is the one procedural change announced in the window [GG-build].
- **Derivative-work etiquette.** After the cmix-lex dispute Bowery ruled that priority notices must go to the Google
  Group or the judges, not encode.su [GG-lex]. Wölk asked the committee not to publish his source if another 1% entry
  was pending [GG-neif2]. Beehive forked neif 1.0 eighteen days after it was published and took 1.26% [GG-beehive].
  Published source is forked within weeks.
- **AI-assisted and automated submissions.** No restriction found. The committee attributes the surge to them:
  Mahoney, "All of this progress is due to AI generated code and (high quality) documentation" [GG-explosion]; the
  press release says contestants using AI "caught the judging committee by surprise; it is now racing to use the same
  tools to automate judging" [GG-press]. Wölk credits Claude Code agents in both READMEs [R-neif1], [R-neif2]. The
  Judging Assistant treats every entry as adversarial [JA-readme]. The friction is with low-content posts: the
  "Rhodium" request (private repo, no size) got a one-line refusal [GG-rhodium].
- Outside the window: Gwern's essay (Jan-Mar 2026) criticises the size penalty and proposes a temporal holdout
  [GWERN]. I saw no committee reaction to it.

---

## E. Submission mechanics

1. **Email all three** with subject "H-Prize Submission": mattmahoneyfl@gmail.com, jabowery@gmail.com,
   marcus.hutter@gmx.net [RULES].
2. **Include the numbered list from the rules:** direct link to `archive9`; one-line run instruction; program names,
   version, options; sizes; approximate times and peak RAM/disk; test machine with Geekbench 5 score; download links
   for executables and documented OSI-licensed source; a document explaining the ideas; build and usage instructions
   [RULES]. Beehive's email is a clean worked example with sha256 sums and a Geekbench result URL [GG-beehive].
3. **If no reply in 5 days**, post to the Google Group asking the judges to check spam for your address, without entry
   details [GG-spam].
4. Mahoney forwards the entry to the Google Group, which opens public comment; the minimum is 30 days [GG-neif2],
   [RULES]. Comments belong on the Google Group [GG-lex].
5. **Follow the Judging Assistant layout for speed** [GG-record], [GG-ja]. Entry directory, kept outside the repo:

   ```text
   NAME/
   ├── entry.env
   ├── archive9
   └── comp9.tar.gz      # one top-level dir: install.sh, build.sh, comp9.args, source, licence, docs
   ```

   ```text
   ENTRY_FORMAT=self-extracting
   EXECUTION_PLATFORM=linux-x86_64
   QUALIFICATION_OS=ubuntu-24.04
   SOURCE_PACKAGE=comp9.tar.gz
   COMPRESSOR=comp9
   COMPRESSOR_FORMAT=executable
   COMPRESSOR_ARGUMENTS=comp9.args
   ARCHIVE=archive9
   ARCHIVE_FORMAT=executable
   DECOMPRESSED_OUTPUT=data9
   ```

   `entry.env` is parsed as data; unknown or duplicate keys are rejected; values are basenames. `ARCHIVE` may be an
   HTTPS URL with optional `ARCHIVE_SHA256`. Formats: `executable`, `upx`, `upx-overlay`, `data` [JA-entrant].
6. **Self-test before submitting:** `./judging_assistance.sh --source-only ../HutterPrizeSubmissions/NAME` builds,
   compresses, decompresses and verifies, giving `SOURCE_ONLY_PASS`. Host needs x86-64 Linux, 16 GiB RAM (32 GiB for
   the two-worker mode), Docker, sudo, 100 GB free, and a kernel with seccomp, Landlock ABI 3 and AppArmor or SELinux
   [JA-readme]. `launch-cloud-judging.sh` does the same on Google Cloud; Wölk's exact command is in [GG-neif2].
7. The archive must write the declared output with no arguments in an otherwise empty directory [JA-entrant].
   Leaders write `enwik9_uncompressed` [GG-neif2], [GG-wolf].

---

## Could not access

- **encode.su, all pages** (`/threads/4539-Hutter-prize-backlog` and every other URL tried): HTTP 403 with a
  Cloudflare "Just a moment..." challenge, via both the fetch tool and curl with a browser user agent. The Wayback
  Machine's seven captures of the thread (29 Aug to 12 Oct 2026) are all stored 403s. I did not try to get around the
  challenge. **Nothing in this briefing comes from encode.su.** Posts known to exist there but unread: Mahoney's
  31 Aug backlog announcement (post 88867) and the cmix-neif 1.0 discussion (post 89229), both linked from [GG-backlog]
  and [LTCB]. Work-in-progress numbers posted only there are missing from A.4.
- The target of the link in Bowery's "Research Program: Compression-Guided Discovery of Transferable Invariants" post
  (link text only survived extraction) [GG-research].
- Not attempted: the zmix writeup beyond LTCB's excerpt, the press-release web copy on spasim.org, the Judging
  Assistant's open pull request, individual Geekbench result pages.
- Read only in part: cmix-neif-3.1 README (first 80 lines and keyword hits of 117 KB), cmix-neif 1.0 and 2.0 READMEs
  (result, prerequisites, determinism, training, future-work and closing sections), ex-girlfriend README (first 40 lines).

## Open questions worth putting to the committee

- Is training on data other than enwik9 permitted if the resulting weights are fully counted in S?
- Has cmix-neif 1.0 been awarded, and will zmix be re-tested on another machine?
- Is a byte-identical rebuild of `comp9` required, or only a working one?
- Which machine will be used for the formal run of a new entry?

---

[GG]: https://groups.google.com/g/Hutter-Prize
[GG-list]: https://groups.google.com/g/Hutter-Prize
[GG-explosion]: https://groups.google.com/g/Hutter-Prize/c/6aDmFPYjlF0
[GG-dec3]: https://groups.google.com/g/hutter-prize/c/Du06DFjdock
[GG-new]: https://groups.google.com/g/Hutter-Prize/c/5CfLI_5M1lA
[GG-rhodium]: https://groups.google.com/g/Hutter-Prize/c/1qsfPQfqAls
[GG-research]: https://groups.google.com/g/Hutter-Prize/c/EpcZeDXl6rg
[GG-neif2]: https://groups.google.com/g/Hutter-Prize/c/BihAbnYZn08
[GG-mdl]: https://groups.google.com/g/Hutter-Prize/c/cMMw3giPFZc
[GG-views]: https://groups.google.com/g/Hutter-Prize/c/XEofV4U3Pns
[GG-wolf]: https://groups.google.com/g/Hutter-Prize/c/K_GFXS4Abac
[GG-press]: https://groups.google.com/g/Hutter-Prize/c/9XdLqqAw2fo
[GG-beehive]: https://groups.google.com/g/Hutter-Prize/c/fBvEDyWzGuo
[GG-updates]: https://groups.google.com/g/Hutter-Prize/c/wEUBFDZisys
[GG-backlog]: https://groups.google.com/g/Hutter-Prize/c/4R6tfJaDHPo
[GG-ja]: https://groups.google.com/g/Hutter-Prize/c/3fAloBeTEeI
[GG-spam]: https://groups.google.com/g/Hutter-Prize/c/I45YlVtjJZ8
[GG-record]: https://groups.google.com/g/Hutter-Prize/c/R7vhqMl6AjY
[GG-build]: https://groups.google.com/g/Hutter-Prize/c/7Ed6oghHyu0
[GG-bwt]: https://groups.google.com/g/Hutter-Prize/c/diP_7RingLU
[GG-assume]: https://groups.google.com/g/Hutter-Prize/c/lzi0HXYD0Uk
[GG-stdlib]: https://groups.google.com/g/Hutter-Prize/c/dxU8QzTND2g
[GG-lex]: https://groups.google.com/g/Hutter-Prize/c/HTCx_bC9C5M
[JA]: https://github.com/jabowery/HutterPrizeJudgingAssistant
[JA-readme]: https://github.com/jabowery/HutterPrizeJudgingAssistant/blob/main/README.md
[JA-entrant]: https://github.com/jabowery/HutterPrizeJudgingAssistant/blob/main/ENTRANT_INSTRUCTIONS.md
[JA-relax]: https://github.com/jabowery/HutterPrizeJudgingAssistant/blob/main/RELAXATION.md
[JA-qualify]: https://github.com/jabowery/HutterPrizeJudgingAssistant/blob/main/qualify-archive.sh
[JA-bench]: https://github.com/jabowery/HutterPrizeJudgingAssistant/blob/main/benchmark.sh
[JA-run]: https://github.com/jabowery/HutterPrizeJudgingAssistant/blob/main/docker/run-archive
[JA-exec]: https://github.com/jabowery/HutterPrizeJudgingAssistant/blob/main/docker/exec-once.c
[JA-limits]: https://github.com/jabowery/HutterPrizeJudgingAssistant/blob/main/lib/prize-limits.sh
[RULES]: http://prize.hutter1.net/hrules.htm
[FAQ]: http://prize.hutter1.net/hfaq.htm
[PRIZE]: http://prize.hutter1.net/
[LTCB]: https://mattmahoney.net/dc/text.html
[R-neif1]: https://github.com/marwoelk/cmix-neif-1.0
[R-neif2]: https://github.com/marwoelk/cmix-neif-2.0
[R-beehive]: https://github.com/galqiwi/cmix-neif-beehive
[R-fx2w]: https://github.com/astOwOlfo/fx2-cmix-transformer-v1/blob/main/writeup.md
[R-exg]: https://github.com/rlanday/ex-girlfriend
[R-neif31]: https://github.com/OleksandrDreval/cmix-neif-3.1
[R-lanning]: https://github.com/thomas-lanning/cmix-neif-2.0/blob/main/research/README.md
[R-ehsan]: https://github.com/Ehsan-Jahanbakhsh/cmix-neif-2.0
[R-mulmlord]: https://github.com/mulmlord/hutter-prize-experiments
[R-mulmlord-survey]: https://github.com/mulmlord/hutter-prize-experiments/blob/main/docs/research-new-approaches.md
[R-sub100]: https://github.com/majax7714/sub100mil
[R-sub100-attic]: https://github.com/majax7714/sub100mil/blob/main/attic/README.md
[GWERN]: https://gwern.net/blog/2026/hutter-prize
