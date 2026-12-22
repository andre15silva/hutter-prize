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

## Jobs (berzelius-2026-371, CPU partition)
| job | what | CPUs × wall |
|---|---|---|
| 18816721 | (a) pack + round trips | 1 × 0:07 |
| 18816732, 18816799 | (c) census re-pricing | 2 × 0:01 each |
| 18816793 | control release build (HP42 only) | 4 × 0:06 |
| 18816794 | coverage build, failed at the cut guard (instrumentation takes addresses) | 4 × 0:01 |
| 18816809 | L1 build with PRL | 4 × 0:07 |
| 18816810 / 18816811 | (a) release / L1 builds with HP97_RANS | 4 × 0:07 each |
| 18816835 | coverage L1 build (exp/97-cov-tmp@0f123c8: guard off, never shipped) | 4 |
| 18816850 / 18816851 | (a) prefix encode / decode, STOP 20,042,800 | 2 |
| 18816852 | (a) real reassembled archive9, 80 min prefix decode vs encoder stream | 2 |
| 18816853 | (d) PRL prefix encode, STOP 35,074,900 vs slot 88's B runs | 2 |
| 18816896 / 18816897 | (b) coverage prefix encode / decode, STOP 20,042,800 | 2 |
| 18816898 | (d) refit export (+ control export) | 2 × 0:17 |
| 18816971 | (d) rANS recode of the refit container | 1 × 0:05 |
