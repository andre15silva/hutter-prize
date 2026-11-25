# Slot 63 — first pick withdrawn (collision)

Claimed 2026-11-25 as "asymmetric compressor: weights derived inside comp9 ship once". After reading the slots:
this is slot 12's family ("ship-once, compressor-derived components", tiers 2/8, measured: comp9 fine-tuning
recovers <= 52 % of the damage, needs 89 %). Lower slot wins; slots 21, 26 and 30 withdrew the same pick.
Slot 63 moves to `board/slots/63-parse-state.md`.

Untried families (my list, written before reading the main line; ceilings in S):
1. asymmetric derivation in comp9 (taken by 12).
2. small raw-byte neural model mixed in, paid by freed hours: <= 0.3 MB net (26/53 measured the ensemble price).
3. deterministic wikitext parse-state features as zero-byte network inputs: 0.1-0.5 MB (claimed in 63-parse-state.md).
4. per-article latent with bits-back refund: <= 0.25 MB + conditioning gain (17 measured ~0; posterior collapse).
5. semi-static n-gram/phrase model computed by comp9, shipped once: ~0 by MDL.
6. bits-back over alternative segmentations: decode time infeasible; 11 measured 3 KB of non-canonical mass.
