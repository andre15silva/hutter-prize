# Slot 14 (fresh explorer): whole-string models of link targets and titles, and three quick bounds

Branch `exp/14-title-dictionary` (worktree `$HP_WORK/wt/14`, scripts in `exp14/`), outputs in `$HP_WORK/runs/14/`.
About 0.1 CPU core-hour used, no GPU.

## 0. Collision before measuring

My first pick was a kNN memory over transformer states, used as an online count model. The leader already has it:
SEMCACHE (README §3.2/§4.1, about -730 KB). I switched before spending compute on it. The slot file keeps the
original text.

## 1. Method: string-level mixture against exact coder costs

Data: slot 09's per-byte dump of the leader (`runs/09-dump10/09-dump/l1_dump.bin`, job 18364229). It has the exact
final cost of every coded byte for the first 49.6 M stream bytes. I used the region behind the two metadata blocks
(from stream byte 13,023,914). That region is 36.6 M bytes and 5.79 MB coded, and it includes the redirect block.

For any span of the stream that a side model can predict as a whole string (a link target, a page title, a template
parameter name), the coder's probability of the true string is 2^-b, where b is the sum of the exact final bits over
the span and its terminator. A side model gives 2^-a. A Bayesian mixture w·P_a + (1-w)·P_b codes the true string at
exactly -log2(w·2^-a + (1-w)·2^-b). Byte by byte this is the usual posterior-weight mixture, so the number is
achievable as an end stage, up to interactions with the SSE and BITLSTM stages that this ignores. w is picked
causally (follow-the-leader over a grid). The oracle bound Σ max(0, b - a) is reported too. Nothing achievable can
beat it.

Stream form used to parse spans:
* `[` alone is `[[` (hent9 swaps runs of one and two).
* The dictionary transform maps `{|}` to `PQR` and `=` to `M`.
* Page heads follow the anchor `20204c2fdf984e0a`.

## 2. Results (region above, exact)

| attempt | strings | coder KB | achievable mixture saving | oracle bound | job |
|---|---:|---:|---:|---:|---|
| 1. global popularity over seen targets/titles | 703,033 targets, 78,814 titles | 1,003.3 + 252.0 | **-1.8 KB / -0.2 KB** | 4.6 / 0.4 KB | 18375853 |
| 2. + co-citation (targets of pages that link to this page), last 8 pages, case split | same | same | **-1.0 KB / -0.2 KB** | 9.2 / 0.6 KB | 18375864 |
| 3. template parameter names given (template, previous param) | 46,561 | 2.2 | -0.02 KB | 0.3 KB | 18375881 |

* The coder pays **6.7 bits** for a link target seen before. The best context string model pays 14.8 bits. Only 4.3 %
  of targets are cheaper under the string model. The transformer (trained on enwik9 itself), the link context and
  SEMCACHE already hold the global link structure. A popularity- or co-citation-weighted closed dictionary adds
  nothing.
* Titles: only 7.6 % had been linked before they appear (10 % prefix, similarity order). Seen titles cost 13.8 bits,
  against 16.6 bits under the model.
* Template parameter names cost **0.38 bits each** in the leader. Template names total 4.9 KB in the region. Nothing
  is left to model.
* Extrapolated to the whole stream (×~10): achievable ≈ -10 to -20 KB. Oracle at most ~100 KB, and no real mixture
  can reach it. **The family is dead.**

## 3. Side bounds measured on the same dump

* **Cold start / per-article latent side information** (job 18375795, `coldstart.py`, `tmplmix.py` part A).
  * The first bytes of a page are *cheaper* than its body: 0.77 bits/byte in bytes 0-64 of long pages, 1.5 at
    1-4 KB, 1.3 after 8 KB.
  * Over all pages, bytes 16-128 cost 0.4-0.7 bits/byte.
  * No excess at page starts is visible that a few bits of encoder-sent topic could remove. The page title (10-25
    bits, irreducible as shown in §2) is the only expensive head.
  * Weak point: the profile mixes in composition (lists and references at the ends of pages).
* **Long repeats** (job 18375897, `matchcost.py`).
  * Bytes whose match-channel length is ≥ 128 are 6.8 % of the bytes but 1.5 % of the bits, at 0.03-0.05 bits/byte on
    hits.
  * Bytes with match length 8-32 carry 47 % of the bits, and on a miss they cost 2.7-2.9 bits.
  * Nothing for a better long-match model to gain.

## 4. What this says

In this region the final coder is only ~3 % below the transformer alone (the dump's `tf` vs `fin`). Every structural
or statistical CPU-side model I tried is beaten by the transformer by a wide margin on its own ground: link targets,
template structure, long repeats, page starts. A model trained 600+ epochs on the test data has absorbed the
*static* structure of enwik9. CPU models only pay where they add *online, instance-specific* memory, and the leader
already has that (SEMCACHE, PPMd, match model). New CPU-side families should be screened first with this dump and
the string-mixture bound. It takes minutes, and it kills ideas cheaply.

## 5. Next (not done)

* The leader's own open item, SEMCACHE fed *into* the transformer during training (retrieval-augmented training
  rather than post-hoc interpolation), is the one retrieval-shaped lever left. It needs SEMCACHE features over the
  whole training stream and GPU retraining, so it is not CPU-falsifiable. Unclaimed.
* An intra-page reordering (categories and interwiki first) is unclaimed. It is ~0 for a perfect model, so I did not
  test it. A CPU proxy cannot resolve the <0.1 % it might be worth.
