# Slot 19 (fresh explorer): multi-stream decoding

**Approach.** Break the assumption that the decoder processes one token stream. Code enwik9 as B independent
interleaved streams (B contiguous segments) so that every transformer call evaluates B positions at once as a
matrix-matrix product (weights streamed once per B tokens). Unlike 08's speculative row batching there is no
speculation and no accept-rate ceiling; the price is B cold starts and lost cross-segment context.
Freed transformer hours convert to S through the existing components (85-150 KB per CPU-hour at the margin) or
fund the deferred bigger transformer (05).

**Deliberately not assumed.** That decoding must be bit-exact with the leader; that a single history is
required by the CPU models; that the 26.5 h of inference is near the core's peak; that batching gains measured
under speculation transfer (or do not transfer) to independent streams.

**Falsifying experiment.** One-core microbenchmark of the shipped inference code at batch 1..16 on a CPU node:
tokens/s per batch size. If the per-token throughput gain at B=4..8 is < 1.3x the family is dead. Then: the
compression cost of splitting into B segments (exact, on enwik9 with the transformer-only and CM proxies).

**Untried families (one line each, ceilings are guesses before measurement).**
1. Multi-stream decoding (this slot): 1.1-2.0 MB if per-token throughput doubles.
2. Integer arithmetic formats for inference (VNNI/maddubs): 0.7-2.5 MB if currently fp32 (likely 08's).
3. Attention cost / linear-time sequence model: attention share of 26.5 h, 0.4-1.5 MB; GPU retrain needed.
4. Disk as a memory tier for CM tables (100 GB temp disk): 0.1-0.3 MB.
5. Distillation from a large GPU teacher into the shipped student: 0.6-1.7 MB; GPU.
6. Long exact repeats removed from the transformer stream: 0.1-0.4 MB (likely 18's).
7. Interwiki-link block model: 0.2-0.5 MB.
8. Compressor-only teacher-forced batched inference funding data-derived weights in comp9 (variant of 12).
9. Reversible text transforms before the tokenizer: 0.1-0.3 MB; retrain needed.

**Result (2026-11-21).** Measured split cost +0.69 % (B=4) and +0.87 % (B=8) of article cost on L1 (jobs 18379154/155).
That is −530 / −660 KB of S against a gross bound of 0.36–1.1 MB of freed time. Dead at the kill line; slot retired.
See `docs/notes/19-multistream.md`.
