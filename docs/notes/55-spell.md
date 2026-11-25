# Slot 55 (fresh explorer): stateful training (killed by reading) and spelled rare words (killed by proxy)

Branch `exp/55-spell` (worktree `$HP_WORK/wt/55`), code `harness/explore55/`, evidence `$HP_WORK/runs/55/`.
Log entries 2026-11-25T12:20Z, 12:45Z, 13:15Z, 17:51Z in `board/log.md`. Compute: ≈ 0.1 CPU core-h, ≈ 0.9 GPU-h.

## Family A: train like you deploy (recurrent state across windows). Dead, no job
Hypothesis: the trainer uses independent windows with fresh KDA state, while the coder carries state, so
carried-state (TBPTT) training would be a gain at zero bytes and zero hours. Upstream's loader
(`training/tf/tree_overlay/zctx/zpdump.py`, `_make_micro_batch`) packs every document as one varlen sequence. It asserts
that it never cuts a document again beyond the coder's own 2^17-row cut. Training and coding therefore reset at the same
boundaries. Across documents is slot 10's "cross-document carry" (dead), and slot 53's untrained view is worse.

## Family C: spell out dictionary bands 3+4 (more rows per byte, zero bytes). Dead
**What.** Drop ranks ≥ 3920 from the word transform, so those words are written in lowercase letters. Case marks and
the transform's partial-word prefix rule (≥ 7 letters) stay. This is the reverse of slot 34's coarser unit, which lost
1.22 % at equal parameters. It is a possible zero-byte buyer of the idle hours.

**Facts (exact, job 18477334).** Upstream's `dict_derive::BuildDictFromInput` gives 54,857 words. Over the whole package
stream (488,038,367 rows):
* band 3: 18.47 M codes, 7.54 letters per word;
* band 4: 0.30 M codes, 9.26 letters per word.

Spelling both bands adds 85.8 M rows (+17.6 %). That is about +4.2–4.7 h of transformer time and +3.1 h of per-bit CPU
stages, against 5.3 h unused today. Bar: −0.78 % of all bits.

**Proxy.** Slot 52's byte transformer (ctx 512, no PPMd prior) on 8 M original rows. Both arms cover the same text,
with equal epochs.

| proxy | in-sample spell − orig | spelled-word rows | other rows | held-out |
|---|---:|---:|---:|---:|
| P1 d128 L4 10 ep (2 seeds) | +3.73 / +4.03 % | +24 % | −1.5 / −1.2 % | +3.9 % |
| P2 d256 L6 20 ep (2 seeds) | +0.01 / +1.03 % | +5.1 / +6.1 % | −1.3 / −0.3 % | +2.7 / +2.5 % |
| P3 d384 L8 20 ep | +1.29 % | +5.5 % | +0.2 % | +1.8 % |
| P4 d256 L6 40 M rows 8 ep | invalid (spelled arm diverged late at lr 2e-3) | | | |

**Reading.** Letters cost about 5–6 % more than the 3-byte codes of the same words at every size above the smallest.
The extra compute per byte makes the surrounding rows cheaper only at the smallest size. The apparent P1 → P2 trend
was seed noise and reverses at P3. Pre-registered kill line met; post-hoc check also negative. Weak points:
* no PPMd prior in the proxy;
* the regime is memorisation (8 M rows), not the leader's ~50 rows/param; P4, the data-rich point, failed to train.

Chart conversion: ≈ −1.49 MB (proxy, extrapolated).

## Other families considered (ceilings, written before reading the main line)
* B: parameter-free KDA state expansion: 0.1–0.3 MB.
* D: top-branch ensemble: dead by arithmetic after slot 53's −0.85 % for a whole second model.
* E: skeleton-first order: chain rule ≈ 0.
* F: number representation: digits 2 % of payload, dead.
* G: program bytes: the custom packer is already tuned.
* H: data-derived tables shipped once: MDL says ≈ 0.

## Next (if anyone reopens it)
Only a data-rich check with the real PPMd prior could change the reading. That means a package built with a truncated
dictionary (slot 52's `build_package52.sbatch` with a modified ENTRY), then a slot 33 rung. I would not spend on it:
the word-row penalty is stable at +5–6 % across sizes.
