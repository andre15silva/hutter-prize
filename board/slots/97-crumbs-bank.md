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

## Jobs
(filled in as they run)
