# Slot 12 (fresh explorer): ship-once, compressor-derived components

**Approach.** S = size(comp9) + size(archive9). Today comp9 (4,042,564 B) carries a full copy of everything the
decoder needs. But comp9 also has enwik9 as its *input*: anything that is a deterministic function of enwik9 and
computable in comp9's spare CPU time need not be inside comp9 at all. comp9 recomputes it from its input and
writes it into archive9, so it is paid for once, not twice. Tier 1: tables already derived from the data
(tokenizer vocabulary, preprocessing dictionary, other statistic tables). Tier 2: parts of the transformer
re-parameterised as closed-form statistics of enwik9 (embedding from co-occurrence SVD, output bias from
log-unigram counts), frozen during GPU training, so comp9 ships only the code that computes them.

**What I deliberately do not assume.**
* that comp9 must contain a copy of every table the decoder uses;
* that comp9 and the decoder must be the same program or equally fast (the compressor knows the whole input);
* that the shipped tables must be the ones used in GPU training bit-for-bit (comp9 computes them on the test
  machine and the archive carries its result, so float differences cost a little quality, never losslessness).

**Falsifying experiment (cheapest first).** Exact byte composition of comp9: how many compressed bytes are
vocabulary / dictionary / embedding vs code vs transformer body, and whether each derivable table can be rebuilt
from enwik9 on one core within comp9's spare time (~5 h). If derivable tables are < ~30 KB of compressed comp9,
tier 1 is dead; tier 2 then needs the embedding share and an L0 retrain with frozen derived embeddings.

**Untried families (my list, ceilings in bytes of S).**
1. this slot (tier 1 ~0.1-0.4 MB, tier 2 up to ~0.5-1.5 MB minus quality loss)
2. asymmetric compressor: teacher-forced batched transformer in comp9, bit-exact with the sequential decoder,
   freeing comp9 hours (enabler for 1 and 8)
3. kNN-LM memory over decoded-past hidden states (0.5-1.7 MB; RAM is the likely killer)
4. approximate output layer from CM shortlist to free decoder hours (0.7-1.2 MB if output layer ~30%)
5. disk-backed CM state using the 100 GB temp disk (85-250 KB)
6. recurrent / state-space model replacing the transformer at equal CPU time (1-3 MB, GPU-expensive)
7. coding tokens through a binary tree matched to the transformer rather than raw byte bits (0.2-0.8 MB)
8. compressor-side fine-tuning: comp9 ships a compact W0, fine-tunes on enwik9 into W' that only archive9 carries
   (~1.9 MB minus loss; needs 2)
