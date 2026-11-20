# Slot 17 (fresh explorer): encoder-optimised per-document steering sent as side information

**Approach.** The compressor knows each whole article before coding it; the decoder does not. Today that
asymmetry is used only for the article order. Here comp9 optimises, per article, a small continuous code z
(a steering vector in an r-dim subspace, added to the residual stream / final hidden state of the frozen shipped
transformer) to minimise that article's code length, quantises it, and writes it into archive9 in front of the
article (paid once, only in the archive; the optimiser is only in comp9, the decoder just adds B z: no extra rows,
~zero decode time). Net gain per article = (NLL reduction from z) - (bits of z). Unlike dynamic evaluation (07),
the adaptation sees the future of the document and is paid in bits, not decoder CPU time; unlike a topic row or
per-window coder settings (10, 11), z is optimised per document by gradient descent, not chosen from a codebook.

**What I deliberately do not assume.**
* that an autoregressive model with a 2,048-row window already infers everything a document-level code could
  tell it ("chain-rule-limited" is a claim about optimal models, the shipped one is finite);
* that side information must be learned jointly with the model on GPU (first test is on the frozen shipped model);
* that the decoder must spend time to benefit (B z is a constant add per article);
* that comp9 has no spare time (teacher-forced batched forward in the encoder is a separate, later question).

**Falsifying experiment.** On ~100-300 real articles of the leader's stream, frozen shipped transformer on CPU:
oracle per-article optimum of z (r = 4..64, at the final hidden state and at a middle layer) with free bits. If the
oracle NLL reduction minus the cost of z quantised to a few bits per dimension is < ~0.3 % of the article bits
(< ~0.25 MB of S before mixing), the family is dead. Then: the same with the CM mix, and the comp9 compute.

**Untried families (mine, ceilings in S).**
1. this slot (0-1.5 MB, very uncertain)
2. automated search over new context-model definitions targeted at the transformer's residual (0.2-0.8 MB)
3. recurrent/state-space model replacing attention (leader already uses KDA layers: likely small)
4. compressor trains (part of) the weights so they ship once (taken by 12)
5. entropy-penalised (MDL) weight training (already in the leader: lambda size term; slot 04)
6. SMT / hardware-thread use inside one core (rules question; 0-1 MB of freed hours)
7. pretraining on external corpora (train = test here, expected ~0)
