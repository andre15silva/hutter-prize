# Slot 97: the measured-crumbs bank (idea I34 of the Dec 22 idea swarm)

Claimed 2026-12-22. Branch `exp/97-crumbs-bank` (worktree `$HP_WORK/wt/97`), based on **c94d7a2** = the source of the
slot 80 candidate (S = 92,961,110: archive 89,193,214 + comp9 3,767,896; release build 18599079 with
`-DHP42_BITL_NORESET=1 -DHP42_SEM_L12=1 -DHP42_SEM_L12_HALF=1` and the b80w_fin container
`$HP_WORK/runs/80-bundle/b80w_fin/export/container.np2.c5`, 3,469,278 B, sha256 11bcf1d7…). CPU only, no GPU,
no full compress or decompress run (the lead bundles one verification run).

## Items
* **(a)** Recode the b80w_fin container with Lanning's lossless row-predicted rANS (`thomas-lanning/cmix-neif-2.0`,
  research/wide-row-rans @ 488c3b2, the code behind 8bcddd4's −14,645 B per copy on the 2.0 container; decoder
  +2,077 B). Exact container bytes on b80w_fin, exact native round trip of all tensors, real release comp9 and
  decompressor bytes. ΔS = Δcomp9 + Δarchive (container and reader code count in both).
* **(b)** Zero-coverage code removal: function coverage from a short instrumented `comp9 -e` prefix run and a short
  prefix decode; candidates are functions never entered; rebuild/pack with them removed; exact packed bytes of
  comp9 and of the decompressor part.
* **(c)** Slot 74's census-income structure (median = L + W·a/f) re-priced against the bits the coder actually spends
  on the position token `o` of `censblock_zahl`'s `kr/o` income tokens (from the slot 80 L1 dump, job 18599029), not
  against uniform.
* **(d)** Codes-fixed row-scale refit (slot 89, strict −0.00024 bits/token) and cmix-wolf PRL/IND: noted for the next
  verification run; PRL/IND bytes estimated if cheap.

## Pre-registered rules (written before any job of this slot)
* An item is **banked** only if its exact ΔS ≤ −3,000 B (real built programs/containers, exact bytes) **and** its round
  trip is exact (native tensor dump identical for (a); coded prefix stream identical to the slot 80 build's and prefix
  decode exact for (a) and (b)).
* **(c) is killed** if the re-priced saving is < 8 KB of S (archive bits only; code bytes ×2 subtracted where known).
* **(b) guard:** a function not entered on a prefix run may still be reached later in the full run (later article
  classes, end-of-stream, archive finalisation, the decoder's inverse transforms after the stream). Removal is
  therefore restricted to functions that are also unreachable on enwik9 by reading (error paths, alternative input
  forms, training/debug code), and each removed body is replaced by a trap (never by `__builtin_unreachable`), so a
  wrong call fails loudly instead of decoding wrong bytes. If the safe set packs to < 3 KB of ΔS, (b) is killed
  without a build of the stripped program for the bundled run.
* Compute cap 48 core-h on berzelius-2026-371 (CPU partition), every job id logged here.

## Results so far (2026-12-22)
### (a) rANS recode of b80w_fin — exact bytes
* Container (job 18816721, `harness/slot97/pack_a.sbatch`): NP2 3,469,278 B (sha256 11bcf1d7…) → chained rANS
  **3,453,325 B (−15,953 per copy)**, sha256 ff6839e9…, FNV 0x82575f71249ba247; 86 matrices in the rANS stream
  (Lanning's 2.0 run replaced 73). Python round trip rebuilds the NP2 file byte for byte; **native round trip EXACT**:
  our loader built for NP2 and with `-DHP42… -DHP97_RANS=1` dumps all 597 tensors identically (43,058,716 B, sha256
  13412674…). File: `$HP_WORK/runs/97-crumbs/a-b80wfin/hybrid.c5`.
* Release build 18816810 (`builds/97-rel-rans`, rev 500e542, HP42 switches + `-DHP97_RANS=1`): **comp9 3,754,078 B
  (−13,818)**: program 214,256 (+2,135), decoder part 186,713 (+2,123), container −15,953.
* Control build 18816793 (`builds/97-rel-ctl`, same rev, switches off except HP42): comp9 3,767,896 B, sha256
  534ce975… = the slot 80 candidate's comp9, so the guarded patches are byte-neutral when off.
* Archive reassembled from the slot 80 archive's payload (`harness/slot97/reassemble.py`; the same tool reproduces the
  slot 80 archive byte for byte from its comp9): **archive 89,179,384 B (−13,830)** ⇒ **S 92,933,462, ΔS −27,648 B**
  (conditional on the payload being unchanged, which holds when the decoded weights are identical; prefix runs below).
* **Prefix checks (all passed):**
  * L1 twin `builds/97-l1-rans` (job 18816811), prefix encode 18816850 to STOP 20,042,800 (13 MB of census/metadata,
    then ≈ 7 MB of transformer-coded articles): coder output identical to slot 88's L1 build of the slot 80 candidate
    (`88-l1-cand`, `runs/88-xover/j1/B1`) at **all 400 checkpoints** (3,373,216 B at 20,042,800); +75 M instructions
    (+0.0002 %) for the rANS weight decode.
  * Prefix decode 18816851 of that stream with the container cut out of an archive: **roundtrip=EXACT**
    (20,042,801 B, sha256 fae130de…).
  * The **real reassembled archive9** (89,179,384 B, sha256 b57e7552…: the packed decompressor of the release build,
    the rANS container, slot 80's payload) run as shipped for 80 min (job 18816852): its decoded coder stream
    (`.cmix.temp`, 19,750,912 B, ≈ 6.7 MB into the transformer-coded articles) equals the encoder's coder input
    byte for byte. So the shipped decompressor loads the rANS container from the archive and decodes slot 80's
    payload.
* **(a) BANKED: ΔS −27,648 B** (comp9 −13,818, archive −13,830), exact round trip on the prefix; the full run checks
  the rest (the payload is the same whenever the weights are, and the native tensor dumps are identical).

### (c) census incomes re-priced — KILLED (< 8 KB)
Job 18816799 (`harness/slot97/census_reprice.py` on the slot 80 L1 dump of 18599029). The census line is stream
bytes 3,743,139–13,023,913 (CPU-only, 1,394,903 B coded). 142,842 income bracket tokens `kr/o`; the coder spends
**8.96 bits per position o (+ its TAB)**, i.e. 2.3 bits *below* uniform-in-2,500 (11.29): the CM/PPMd contexts of the
census line already take more than the interpolation structure offers. Slot 74's structured model priced against what
the coder spends (136,907 tokens matched to their pages by the 4-tuple of positions, 95.8 %):

| field | coder bits/o | structured (lognormal f prior) | Δ if the coder were replaced |
|---|---:|---:|---:|
| household | 9.45 | 9.97 | +2.2 KB (worse) |
| family | 9.04 | 9.74 | +3.0 KB |
| male | 9.12 | 9.67 | +2.4 KB |
| female | 8.97 | 9.53 | +2.4 KB |

Replacing the position coding loses ≈ 10 KB; the best static mixture of coder and structured model (λ fitted on
one half of the records, scored on the other) saves **0.2–0.7 KB**. Below the 8 KB kill line: killed. (The male/female
f prior is not fitted; household/family use slot 74's priors.)

### (d) codes-fixed row-scale refit (slot 89) exported, and its rANS recode
* Job 18816898 (`harness/slot97/refit_export.sbatch`, slot 80's own export scripts): control export of b80w_fin's
  model reproduces the shipped container exactly (3,469,278 B, sha256 11bcf1d7…); slot 89's refit
  (`runs/89-gap/srefit/model.tch`, strict −0.0002384 bits/token, job 18650947) exports to **3,469,262 B** (−16 B),
  sha256 2f8c5895…, FNV 0x1ceff14eeb9d41ea: `$HP_WORK/runs/97-crumbs/refit/refit/container.np2.c5`. (The job is
  marked FAILED only because its last `cmp | wc` line returns 1 under pipefail; both exports finished.)
* Its rANS recode (job 18816971): **3,453,265 B** (−15,997 per copy), sha256 799ce50c…, FNV 0x8bae45ca8a66ba37,
  native round trip EXACT (dump sha256 9a522309…): `$HP_WORK/runs/97-crumbs/a-refit/hybrid.c5`. This is the container
  for the bundled run if b80w_fin stays the model; the refit's −0.00024 bits/token (≈ −7…−11 KB at s 0.5…0.734) is
  an L0 prediction that only the full run measures.

### (b) zero-coverage code — KILLED (safe set ≈ 0.25 KB of S)
* Static part first (`harness/slot97/dead_text.py` = the build's own cut guard plus a complement listing, on the
  release image `builds/80-rel-b80wfin-b5h`): only 22 code sections (2,325 B unpacked, mostly `main`'s argv branch
  and crt) below `.encoder_only` are unreachable from the decoder entry. Upstream's linker script already moves
  everything statically encoder-only out of the decompressor.
* Dynamic coverage: build `97-l1-cov` (job 18816835, `-finstrument-functions-after-inlining` + `harness/slot97/cov_rt.c`;
  tree `exp/97-cov-tmp@0f123c8` with the cut guard off, because the hook calls take function addresses), prefix
  encode 18816896 and decode 18816897 to STOP 20,042,800 (decode EXACT). `harness/slot97/cov_analyze.py` maps the
  first-entry addresses to the release image's functions (`runs/97-crumbs/cov/coverage.tsv`):

| release code, decoder part (counts in comp9 and archive9) | unpacked B | ≈ packed (×0.327) |
|---|---:|---:|
| entered by the prefix encode and decode | 404,855 | |
| entered by the encode only | 26,240 | 8,580 |
| entered by neither | 21,506 | 7,032 (ceiling ΔS ≈ −14 KB) |

* By reading, the never-entered 21.5 KB is: the decoder's post-stream stage, which a prefix decode never reaches but
  every full decode runs (`decode_txt_wit` 4.8 KB, `cen_dec_cb`, `census_block::{SeiteDek, Entnehmen, LiesBlock,
  Setze, …}`, `comment_form::DekodiereCb`, `split4Decomp`, `Dictionary::Decode`, `phda9_resto`, `sort`, …); teardown
  destructors that a stopped run skips; static initialisers (`.text.startup`, not instrumented); data-dependent
  kernels (`qsparse4_dense_add` runs when an MLP row is dense, `zb_rope_fall` beyond the rope table). Only the error
  handlers (`transformer::Fail`, `metablock::Fail`, `die`, `msg_stop`, `msg_note`, `Help`, `Oom`, `HeapVoll`,
  ≈ 380 B unpacked, ≈ 0.25 KB of S) are safely removable. The "encode only" 26 KB is shared code (census
  `cen_m_*`, `metablock_form::Unpack`, `text_start::Unpack`, the dictionary constructor, `~Predictor`) that the
  decoder needs after the stream. **Below the 3 KB bar: killed without a stripped build**, as pre-registered.

### (d) cmix-wolf PRL measured on our engine — negligible; IND not measured
* PRL (per-row mixer decay) ported behind `-DHP97_PRL=1` (commit 500e542); L1 build 18816809, prefix encode 18816853
  to STOP 35,074,900 against slot 88's eight identical B runs: **−39 B** of coder output at 35.07 M (5,797,565 vs
  5,797,604; −39 B at 8.2 M, −56 B at 16.3 M, −48 B at 24.5 M: flat once the transformer is live), while the L1 comp9 grows +489 B
  (3,769,090 vs 3,768,601), i.e. ≈ +1 KB of S with the decoder copy. **Net positive: dropped.** On beehive's engine
  the four wolf levers gave −23.9 KB in the first 16 MB of coded stream; neif 2.0 already has E1/E3b, and PRL's share
  does not transfer.
* IND (cmix-wolf's restored doubly-indirect models) needs two tables of 16 M + 32 M uint32 (192 MB) at the 10 GiB
  clamp, taken from the PPMd pool, plus two mixer inputs and run time: not a free crumb, not cheap to measure (an L1
  at ≥ 10 % with a memory trade-off). Not measured; left for a slot that prices memory.

## Bundled verification run (plan for the lead; nothing launched here)
1. **Container.** Take the NP2 container the bundle ships (b80w_fin; slot 89's refit `runs/97-crumbs/refit/refit/
   container.np2.c5`; or slot 99's frz2/fp32 export) and recode it:
   `sbatch -A $HP_ACCOUNT --export=ALL,IN=<np2>,OUT=<dir> $HP_WORK/wt/97/harness/slot97/pack_a.sbatch` (5 min, 1 CPU).
   Require `native_tensor_roundtrip=EXACT` in `<dir>/result.env`. Already done: b80w_fin → `a-b80wfin/hybrid.c5`
   (3,453,325 B), refit → `a-refit/hybrid.c5` (3,453,265 B).
2. **Release build** from `exp/97-crumbs-bank` (code = c94d7a2 + the guarded reader; PRL stays off):
   `sbatch -A $HP_ACCOUNT --export=ALL,SRC=$HP_WORK/wt/97/compressor,REV=<sha>,NAME=<name>,CONTAINER=<dir>/hybrid.c5,
   DEFS="-DHP42_BITL_NORESET=1 -DHP42_SEM_L12=1 -DHP42_SEM_L12_HALF=1 -DHP97_RANS=1" $HP_WORK/wt/97/harness/slurm/ltbuild.sbatch`
   (7 min, 4 CPUs). With b80w_fin this reproduces `builds/97-rel-rans/comp9` (3,754,078 B, sha256 b8c8fed7…).
   Other slots' code changes stack: their switches go into DEFS, the reader is independent of the coder.
3. **Pre-flight** (≈ 2.5 h on 2 CPUs, optional for b80w_fin, which passed it here): an L1 twin (same DEFS +
   `-DL1_HARNESS=1`) and `ltrun.sbatch MODE=enc STOP=20042800`; its `l1_progress.tsv` must equal that of an L1
   build of the same NP2 container without `-DHP97_RANS=1` at every checkpoint (`harness/slot97/cmp_progress.py`).
4. **Full compress then decompress**, as for slot 80 (`harness/slurm/fullrun.sbatch`, `-c 2`, ≈ 7.5 GPU-h each).
5. **Expected S.** With b80w_fin and no other change: comp9 3,754,078 + archive 89,179,384 = **92,933,462**
   (−27,648 vs 92,961,110; the archive is exact if the payload is, as the prefix checks indicate). With the refit
   container: comp9 ≈ 3,754,018 (container −60; not built, the FNV constant may move the packed program by a few bytes), archive = 186,713 + 3,453,265 + new payload + 8, where the refit's
   −0.00024 bits/token predicts a payload about 7–11 KB smaller (L0 only, to be measured by the run).

## Jobs (berzelius-2026-371, CPU partition; core-h = allocated CPUs × elapsed)
| job | what | core-h |
|---|---|---:|
| 18816721 | (a) pack b80w_fin + Python and native round trips | 0.08 |
| 18816732, 18816799 | (c) census re-pricing | 0.02 |
| 18816793 | control release build (HP42 only) = slot 80 comp9 | 0.43 |
| 18816794 | coverage build, stopped by the cut guard | 0.04 |
| 18816809 | (d) L1 build with PRL | 0.44 |
| 18816810 / 18816811 | (a) release / L1 builds with HP97_RANS | 0.87 |
| 18816835 | (b) coverage L1 build (exp/97-cov-tmp@0f123c8) | 0.53 |
| 18816850 / 18816851 | (a) prefix encode / decode, STOP 20,042,800 | 5.28 |
| 18816852 | (a) real reassembled archive9, 80 min of decoding | 2.67 |
| 18816853 | (d) PRL prefix encode, STOP 35,074,900 | 6.04 |
| 18816896 / 18816897 | (b) coverage prefix encode / decode | 5.28 |
| 18816898 | (d) refit export + control export (FAILED only at its last `cmp` line) | 0.57 |
| 18816971 | (d) rANS recode of the refit container | 0.08 |
| **total** | | **22.3** (≈ 1.4 GPU-h eq; cap 48) |

## Status: done (2026-12-22)
(a) banked −27,648 B of S (rides the next verification run); (b), (c) killed at their pre-registered lines; (d) refit
exported and recoded for that run, PRL measured net positive (dropped), IND not measured.
