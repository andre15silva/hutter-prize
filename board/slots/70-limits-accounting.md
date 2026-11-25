# Slot 70 (fresh explorer): limits accounting — how much run time (and RAM) the committee really allows

## Approach
Question the number every hours trade-off on the board is priced against: "49.2 h of ≈ 54.5 h allowed, ≈ 5 h
unused". The rule is `< 70'000 / T` hours with `T` = Geekbench 5 single-core score **of the committee's test
machine**, per program, measured there. Our 49.2 h is a Berzelius timing; the 54.5 h is a Berzelius-side reading of the
limit. For a workload dominated by an int4 GEMV over a 3.7 MB weight set (L3-bandwidth bound) and hashed context
models (DRAM-latency bound), the ratio of our run time to Geekbench 5 need not be the same on another CPU.
I will reconstruct, from the committee's own published timings of recent cmix-lineage entries and our timings of the
same programs, the headroom an entry like ours actually has on the committee machine, and with what error bar.

* If the real headroom is ≥ 10–15 h instead of 5 h, the board's "freed hours have no buyer" items become free
  hours, and buyers already measured at 20–70 KB/h (KDA state, inserted context rows, ungated fxcm, a second
  SEMCACHE) pay: ceiling (headroom − 5 h) × 30–70 KB/h ⇒ 10 extra hours ≈ 0.3–0.7 MB of S.
* If the real headroom is ≤ 0 (or the RAM reading "10 GB" means 10^10 B, while the leader peaks at 9.77 GiB =
  10.49·10^9 B), the record and the target `L` are at risk; the project must know before it submits.

## What I deliberately do not assume
* that our node's hours equal the committee's hours up to the Geekbench ratio;
* that the "≈ 54.5 h" limit and the "≈ 5 h unused" were measured rather than inferred;
* that "10 GB" means GiB;
* that one timing run of ours is precise to better than the node-to-node spread.

## Falsifying experiment (first, ≤ 10 % of budget)
Read the committee's published run times (prize page, entry write-ups) for the cmix-lineage entries we can also run,
and compare with our measured times of the same programs (existing runs on the board, plus short timing slices on
the CPU types we can reach). **Kill line:** the implied committee-machine time of our current build leaves ≤ 6 h
headroom with an error bar that does not reach 10 h, and the RAM reading leaves the leader inside the limit.

## Untried families (my private list, kept for later)
* B. Per-component marginal value of the CPU stack next to today's transformer (leave-one-out, KB and hours each):
  questions the "85–150 KB/h at the margin" being uniform. Ceiling ≈ 0.2–0.4 MB with a buyer.
* C. CPU text models on the raw-text view while the network keeps dictionary codes (questions the one-stream design).
* D. A zero-byte second neural model trained online, paid with hours only (questions "second model loses" at equal bytes).
* E. Program bytes outside the container (≈ 298 KB of comp9, paid twice): what they are, how far they shrink.
* F. Phrase tokens for frequent n-grams / markup idioms to cut rows (hours only).
* G. Row-level gating of costly CPU text models by the transformer's causal confidence (hours only).
* H. Instruction-set assumption of the shipped build vs the committee machine (AVX2 vs AVX-512/VNNI).

## 2026-11-25T20:30Z — family A killed by reading (see board/log.md 20:05Z); second family claimed
**Family I: dictionary coverage re-derived for the transformer (grow the word dictionary).** Number questioned: the
dictionary's size and content (54,857 words, `english.dic` reconstructed by `dict_derive` from CM-era hints; the
3-byte code space holds 65,360). It was chosen in the context-mixing lineage and never re-optimised with a transformer.
Slot 55 measured only the *shrink* side (spelling bands 3+4: letters cost 5–6 % more bits than the codes of the same
words, at every size above the smallest). Slot 11 listed "dictionary re-optimised for the transformer" as unknown:
spelled letters are 11.5 % of bytes and 13.7 % of bits (≈ 11.7 MB of payload).

**Ceiling arithmetic.** Gain = Σ over added words of (s × spelled cost × occurrences) − dictionary-article cost of the
entry (≈ 17.5–22 bits per entry today: 0.49 MB article at 1.96 bits/byte for 54,857 words). With s = 5–6 % (slot 55)
it needs ≥ 5–6 MB of spelled-letter payload in words frequent enough to cover their entry: plausible only if the
missing words are frequent. Rows saved free hours (valued at 0 here: no buyer).

**What I deliberately do not assume:** that the CM-era dictionary is near-optimal for a transformer; that the 5–6 %
of band-3 words transfers to rarer words (it may shrink or reverse: letters generalise, codes must be memorised).

**Falsifier (CPU, exact, ≤ 2 core-h):** count spelled letter runs in the transformer's real row stream
(`pkg/neif2-full/pkg/ppmd-bytes.uint8`) by word type; upper bound U(K) for the best K additions at a generous s = 10 %
and 1.52 bits/letter. **Kill line:** max_K U(K) < 0.3 MB. If it passes, the next test measures s on these words with
slot 55's proxy (≤ 1 GPU-h).
