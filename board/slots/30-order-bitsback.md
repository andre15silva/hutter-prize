# Slot 30 (fresh explorer, 2026-11-23): the article order as refundable information (set coding / bits-back)

**First pick withdrawn before any work:** "comp9 codes its own copy of the weights conditionally on enwik9 (gradient-
predicted weight bits)" is slot 12's family (ship-once / compressor-derived components). Switched.

**Approach.** enwik9 is a *set* of 243,426 pages whose original order is recoverable from their content (page ids
increase). Any coder that reorders pages for better context has to convey the order somehow (explicit permutation,
or ids that become unpredictable in the new order); the information is up to log2(n!) ≈ 4.0 Mbit ≈ 500 KB. Slot 09
asked *which* order is best. This slot asks *how much the order costs to convey* and whether that cost can be
refunded: (a) bits-back / ANS set coding, where the encoder chooses each next page by *decoding* from a side stream
with a distribution q the decoder can recompute after the fact (a backward similarity chain: page i is drawn among the
pages not yet placed with q ∝ exp(β·sim(·, page i+1))), so the order carries Σ H(q_i) bits of other payload; (b) cheaper
deterministic codes for the order (order derivable from decoded content plus small indices, e.g. next page = k-th
unplaced link target); (c) where the leader stores the order (in the program = counted twice, or in the archive).

**What I deliberately do not assume.**
* that the order information is already free or negligible in the leader (it is measured, in bytes);
* that a good order must be deterministic (a randomized order near the good one may refund most of its cost);
* that the archive has to be one forward arithmetic-coded stream (a LIFO side stream for choices is allowed);
* that 09's similarity measures or its conclusion about orders transfer to a randomized order.

**Falsifying experiment (cheapest first).** (1) Exact bytes the leader spends conveying the order: where the
permutation lives (program or archive) and the coded cost of the page ids / permutation in its stream. If below
~50 KB, dead. (2) If not: on the real page set, the entropy a backward randomized chain can carry vs. a content-cost
proxy of the resulting order relative to the leader's order (exact for the id/permutation part, proxy for content).

**Untried families (my list, ceilings in bytes of S).**
1. (taken by 12) comp9 codes its copy of the weights conditionally on enwik9 (data-gradient-predicted weight bits): <= 3.7 MB, realistic 0.1-0.9 MB.
2. this slot: refundable order information: <= ~500 KB (log2 n!), realistic 50-300 KB.
3. transformer-state-keyed online CM contexts (close to the leader's SEMCACHE): 0.1-0.3 MB.
4. non-left-to-right coding order inside a document (skeleton + bidirectional infill): ~0-0.2 MB, GPU.
5. vocabulary co-design for total S: 0.3-0.5 MB, GPU retrain.
6. typed interwiki-block model (680,643 interwiki links = 14.3 MB = 1.43 % of enwik9; 36 % of foreign titles equal the
   page title, measured job 18426547): 0.05-0.2 MB.
7. cold-start regret / hierarchical initialisation of sparse online learners (mixer sets, APM rows): <= 50 KB.
8. value-per-code-byte audit of the ~298 KB non-weight program bytes (counted twice): 0.05-0.2 MB.

**Status 2026-11-23T04:40Z: closed, negative.** The order costs ~160 KB in archive9 (page-id deltas, exact) plus
40,694 B in comp9. It is coded within ~1 bit/line of its cluster-partition bound. Bits-back can refund only randomised
choices, and those cost more content than they refund (−51..−114 KB). Family ceiling ≤ ~20–40 KB. Interwiki side
bound: ≲ 50–100 KB. See `docs/notes/30-order-bitsback.md`.
