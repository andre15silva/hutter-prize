# Slot 12 (fresh explorer): ship-once (compressor-derived components)

Branch `exp/12-ship-once` (worktree `$HP_WORK/wt/12`, code in `harness/explore/12/`), evidence `$HP_RUNS/e12/`.

## What
S = size(comp9) + size(archive9). comp9 (4,042,564 B) also has enwik9 as its input. Anything the decoder needs that comp9
can compute from enwik9 in its own spare CPU time does not have to be inside comp9: comp9 computes it and writes it
into archive9, so it is paid once, not twice. I did not assume that comp9 must carry a copy of every table the decoder
uses, or that comp9 and the decoder must be equally fast.

Three tiers:
1. Tables that are already statistics of enwik9 (dictionary, vocabulary, other side tables).
2. Transformer tensors that could be replaced by closed-form statistics of enwik9 (input/output tables).
3. The transformer body: comp9 ships a cheaper W0 and fine-tunes it on enwik9 in its spare time into W', which only
   archive9 carries. comp9 saves |C(W0) − C(W)| once; it pays if CE(W') − CE(shipped) < |ΔC0| / 56.65 MB per bit/token.

## Measurements

**Tier 1: already exploited by the leader (exact composition, docs/landscape.md §2 and §1.1).** The 520,804 B
dictionary is derived at run time from enwik9 plus a 47,166 B hint package and travels in the stream. The article
order is a rule plus a 40,694 B residual in the compressor only. Transformer units are bytes (alphabet 208), so there is
no vocabulary table. The items counted twice are the transformer container (3,744,629 B), the shared program
(~161–184 KB packed) and BITLSTM (22.7 KB packed). None of these is a statistic. Tier 1 is worth **0**.

**Tier 2: ≤ 76 KB ceiling (exact, slot 03's per-tensor table).** Token embedding 18,166 B, output head 18,890 B,
prior embedding 17,491 B and value embeddings 21,708 B add up to 76,255 B of container. That is the whole saving even
if they could be computed from enwik9 at no loss of quality. A 208×192 learned table is not a closed form of
co-occurrence counts, and slot 03 found these tables are among the most damage-sensitive tensors (zeroing them is what
made c01 cost +0.23 bits/token). Realistic value is a few KB. Not pursued.

**Tier 3: the budget (measured) and the decisive test (GPU, not yet run).**
* comp9 spare time: 54.52 − 49.18 = 5.3 h (published timing). Full teacher-forced batching of comp9's transformer saves
  another ≈ 6 h (slot 08's measured C(n), "full batching ×0.76"). That gives **≈ 11 h of one core**, and only in the
  compressor.
* One-core training throughput of a model with this geometry (d 192, 16 layers [KDA×3, attn]×4, MLP 1024, 8.9 M
  parameters, fp32 PyTorch, fake int4 STE), job **18375314** on an EPYC 9534 (Zen 4, AVX-512), pinned to one core,
  sequence 2048. Output: `$HP_RUNS/e12/bench-18375314.out`.

  | variant | train rows/s | M rows/h | forward-only rows/s |
  |---|---:|---:|---:|
  | QAT, naive (Python) KDA recurrence | 116 | 0.42 | 847 |
  | fp32, naive KDA | 72 | 0.26 | 566 |
  | QAT, KDA recurrence skipped (matmul + attention bound) | 757 | 2.73 | 2,579 |
  | fp32, KDA recurrence skipped | 771 | 2.78 | 2,666 |

  An optimised trainer sits between the naive-KDA and the no-KDA rows. On the target Zen 3 (AVX2, half the vector
  width) it would be about 1.5–2.5 M rows/h. **Budget: about 15–30 M rows, i.e. 3–5 % of one epoch (571 M positions)**,
  against upstream's ~400 bf16 + 96 QAT epochs.
* Damage the fine-tune has to remove (slot 03, GPU on C40): c05 snap7 on 37 % of rows, −102.7 KB per copy,
  +0.0205 bits/token, break-even once 0.0018, so **91 % recovery** is needed. c06, −305 KB, +0.0583, break-even 0.0054:
  91 %. c07 snap7-full, −617 KB, +0.0957, break-even 0.0109: **89 %**.
* Prior evidence against (weak, different regime): slot 04's arms show that QAT at upstream's LR moves the model
  *away* from the shipped point for whole epochs (shipcont train bits 1.42–1.47 during epoch 1, vs 1.405). Recovery
  from a PTQ start (+0.195) still sat ~0.08 above its end point after one full epoch. Both used high LR and a
  restarted size term, so they do not settle the low-LR, small-budget case.
* **Decisive test, written and CPU-rehearsed, needs a GPU:** `harness/explore/12/gpu/ftrec.sh`, bound with
  `bind12.sh`. Four arms: shipped control, c07 at two LRs, and c05. Each is a constant-LR QAT fine-tune of 114
  optimizer steps × 262,144 positions (≈ 30 M rows, the upper end of the budget), with checkpoints at ~10 M and
  ~30 M rows and a strict C40 evaluation of each. Cost ≈ 2–3 A100-hours. Result: `$HP_RUNS/e12/ftrec/report.txt`.
  **Kill criterion: no arm recovers ≥ 89 % of its damage at 30 M rows.**

## What it would take to ship (only if the test passes)
A deterministic one-core QAT trainer inside comp9 (C++, the engine's forward plus a backward pass, Muon/AdamW).
Teacher-forced batched inference in comp9 to free the ~6 h. The NP2 writer inside comp9, so it can write W' into
archive9. The decompressor is unchanged. Float differences across machines are harmless, because W' is computed once,
by comp9, and shipped. Several weeks of engineering. Ceiling ≈ 0.1–0.6 MB (c05…c07 sizes), less whatever the
fine-tune fails to recover.

## Families considered (written before reading the main line)
1. ship-once (this note). 2. Asymmetric batched compressor: only an enabler; measured by slot 08 (×0.76).
3. kNN-LM over hidden states: already in the leader (SEMCACHE). 4. Approximate output layer: the head is
208×192, about 1 % of compute, so dead. 5. Disk-backed CM state: PPMd already pages a 14 GB sparse file.
6. A recurrent/SSM replacement: 12 of 16 layers are already KDA linear attention. 7. A token binarisation tree
matched to the transformer: open, ceiling unknown. 8. Compressor-side fine-tune: this note's tier 3.

## Family 7: binary decomposition of the coder alphabet (negative, proxy)
The coder codes each of the 208 stream symbols as a path in the byte tree over its byte value. Bits that the alphabet
forces are skipped. A 208-way predictor costs the same under any tree (chain rule), so a different tree can only help
through the bit-level models and mixing, or by coding fewer binary decisions.

**How it was measured.** `harness/explore/12/bintree/bintree.c` runs on the real C40 coder stream. It uses the
leader's PPMd rows, marginalised onto every node of the tree, together with order-0/1/2 bit models keyed by node and
a logistic mixer selected by node. The PPMd-alone cost is the same under every tree to within 1e-5, which confirms the
set-up. Three slices of 5 M symbols each; jobs 18375449 and 18375497.

**Result.** The leader's byte tree is the best tree in every slice. A random permutation is +0.9 to 1.6 % worse,
Huffman +1.4 to 2.0 %, a semantic Ward-clustered tree +0.11 to 0.34 %, and the size-balanced clustered tree
(−17 % decisions) +0.33 to 0.62 %. The time-for-bits trade is at best neutral. The proxy also leaves out the Gram
automaton, which favours the byte tree. Family closed after three attempts.

## Tier 3 result (GPU job 18375392): NEGATIVE
| arm | C40 bits/token: 0 / ~10 M / ~30 M rows | recovered at 30 M | needed |
|---|---|---:|---:|
| shipped control, LR ×0.05 | 1.279962 / 1.280848 / 1.279960 | — | — |
| c05, LR ×0.05 | 1.300447 / 1.296410 / 1.294477 | 29 % | 91 % |
| c07, LR ×0.05 | 1.375622 / 1.351035 / 1.342469 | 35 % | 89 % |
| c07, LR ×0.20 | 1.375622 / 1.342866 / 1.325459 | 52 % | 89 % |

The fine-tune is harmless on the shipped point, but on a one-core budget it recovers at most about half the damage.
The best arm is net about 1.96 MB worse in S. The ship-once family is closed.
