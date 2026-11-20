# Slot 10 (fresh explorer): computable numbers, then bytes decoupled from FLOPs

Branch `exp/10-shared-layers` (worktree `$HP_WORK/wt/10`), code in `harness/explore/10/` and `harness/gpu/share10/`.
Run outputs in `$HP_WORK/runs/10-computable/`. About 32 CPU core-hours used, no GPU.

## 1. Computable numbers (claimed family): dead

**Idea.** Unit conversions and other derived numbers are a deterministic function of the text in front of them.
A reversible transform could drop their digits instead of predicting them.

**Measured** (`count_conv.py`, job 18363762, all of enwik9, my own rule set: 36 unit spellings in 7 dimensions,
`<A> <u1> (` / `or` / `/` `<B> <u2>`, B is derivable if it equals A·f rounded to B's decimals or significant digits):

| zone | exact | off by 1 ulp | not derivable |
|---|---:|---:|---:|
| non-census pages: instances / digits of B | 14,784 / 38,511 | 1,841 / 5,372 | 5,458 / 19,790 |
| census pages: instances / digits of B | 87,856 / 208,074 | 4,712 / 11,089 | 474 / 1,825 |

Even at log2(10) = 3.32 bits per digit (no better than uniform), dropping every derivable non-census digit saves at
most 18 KB of S, or 26 KB if the non-derivable ones are counted too, before code (×2). The census numbers already go
through the leader's census block (ridge regression, nearest places). The leader also feeds conversions, infobox
pairs and ages to the transformer as fed-not-coded hint blocks (`src/computed_values.h`). Below the 100 KB kill line.

## 2. Bytes decoupled from FLOPs (switched family)

**Idea.** The transformer is limited by run time (FLOPs) and by bytes (container ×2), but the trained model is
untied: every FLOP has its own shipped weight. At equal FLOPs one can ship fewer bytes by:
(C) sharing layer weights across depth in a cycle, (D) C plus per-layer LoRA deltas, (E) PRNG-generated frozen
matrices (zero bytes). The only question is whether CE rises by less than the bytes are worth.

**What I deliberately did not assume.** That a shipped parameter must be unique; that the authors' architecture
search covered sharing. Upstream's trainer has `mlp_weight_sharing_pattern` / `attention_weight_sharing_pattern`
(set to the identity everywhere) and the C++ engine's spec says "No weight sharing". No entry or slot reports a
sharing measurement.

**CPU proxy** (`share_proxy.py`, `share_analyse.py`). Byte-level pre-norm transformers: d 128, 4 heads, MLP 512
ReLU², ctx 256, AdamW, cosine schedule. Trained on enwik9[300M : +8M] and scored **in-sample**, as the real model
is (held-out also reported). Untied arms give the curve L = a + b·ln N. Each sharing arm is placed on that curve:
r = N_eff / N_shipped. Two regimes: 3 epochs on 8 MB (jobs 18363853-859) and 30 epochs on 1 MB, a memorisation
regime (jobs 18364638-642).

| arm | shipped params | in-sample bpc, 3 ep | r | in-sample bpc, 30 ep | r |
|---|---:|---:|---:|---:|---:|
| A: 8 untied (seed 0 / seed 1) | 1,673,344 | 1.8047 / 1.8127 | – | 1.2919 | – |
| A6: 6 untied | 1,279,616 | 1.8883 | – | 1.4359 | – |
| B: 4 untied | 885,888 | 2.0272 | – | 1.6236 | – |
| C: 8 layers from 4 blocks (cycle) | 886,912 | 1.9627 | 1.19 | 1.5388 | 1.18 |
| D: C + rank-8 LoRA per layer | 1,017,984 | 1.9300 | 1.14 | – | – |
| E: 8 untied, MLP-up PRNG-frozen | 1,149,056 | 1.9754 | 0.89 | – | – |

* **E is dead.** Frozen random matrices are worth less per shipped parameter than simply removing them (r < 1),
  and they still cost FLOPs.
* **D:** LoRA deltas are worth less than their bytes.
* **C:** each shipped parameter of a cycle-shared stack is worth about 1.18-1.19 untied ones, in both regimes.
  The seed spread of 0.008 bpc gives r ± ~0.025.

**Conversion to S (weak).** Halving the unique block parameters of the real model saves about 1.83 MB of
container, i.e. 3.66 MB of S. It costs β·ln(2/r)·56.65 MB, where β = −dCE/dln N is the real model's slope at
equal FLOPs, which has never been measured on the full package. Break-even is **β\* ≈ 0.123 bits/token per ln N**
(0.088 of CE).

| assumed slope β | source | estimated ΔS |
|---|---|---|
| Kaplan-like (0.076 relative) | literature | about +0.5 MB saved |
| proxy slope (0.18 relative, 3 epochs) | measured here | −3.8 MB |
| proxy slope (0.36 relative, 30 epochs) | measured here | −11.5 MB |

Slot 05's C40 pilot (p768: +0.142 bits/token for −17 % of the parameters, about 0.6 relative) also points the
steep way. **My estimate: probably negative at real scale; confidence low.**

**Real model.** The adjacent MLPs of the shipped model share almost nothing. After greedy alignment of hidden units
their mean matched cosine is 0.16-0.18, about what random vectors give (`mlp_share_init.py`). A sharing arm
therefore has to retrain the shared MLPs; it cannot inherit them.

## 3. What it would take, and the next experiment

* **Cheapest decision, no new GPU time.** Slot 05's full-package p768 arm. If |ΔCE(p768)| < ~0.023 bits/token
  (β·ln(9.29/7.71) at β\*), the real slope is below break-even and sharing is worth a GPU arm.
* **Direct test (GPU script written and CPU-tested, not submitted).** `harness/gpu/share10/arm.sh` with
  `arms/full-adj.env`:
  * The 16 MLPs are shared by adjacent pairs: 9,285,596 → 6,139,868 parameters, −2.52 MB of S at 3.2 bits per
    parameter, with FLOPs unchanged.
  * It uses upstream's sharing override and matches the train-a recovery run (same cfg).
  * At the epoch-32 evaluation (control 1.367305) it pays if the gap is < +0.0445 bits/token and still closing.
  * Cost: about 4 GPUs × 4.5 h ≈ 18 GPU-h. `arms/c40-adj.env` is an optional 2 GPU-h pipeline smoke test against
    slot 05's C40 control.
  * CPU-tested: the init strict-loads into `rx3.build_model` + `arch.install` with the pattern, and the shared
    tensors alias. Not tested: anything on a GPU (rx7q/fastmuon with aliased parameters, NP2 export of shared
    weights, the C++ engine, which needs one pointer per layer).
* If the slope turns out steep, this family is closed: the real model is capacity-bound, and unique parameters are
  what it pays for.

## 4. Update (lead's hold on the GPU request)

* The sharing arm stays a variation of slot 08's tying pilot, which uses averaged partners (eval0 7.885 bits/token).
* The arm's init is now **copy-first**: each shared MLP is the first layer's MLP of its pair, unchanged.
  * Set in `arms/full-adj.env` and `arms/c40-adj.env`, `SHARE_MODE=first`, `exp/10-shared-layers@d164bb0`.
  * An aligned average is useless here: the partners' matched cosine is 0.16-0.18.
  * Distillation is the untried alternative.

## 5. Family 7: separate prose and markup streams (transformer skips markup) — dead

**What the leader already does.**
* Drops the XML wrapper and remaps the markup symbols (`{`→`P`, `|`→`Q`, `}`→`R`).
* Re-encodes link syntax and tags.
* Has a gate automaton (`src/tf1/tf1_gate.*`) with zones that can stop feeding the transformer or mask its
  prediction. Only the metadata blocks are gated in the shipped build.
* Article markup is fed and predicted by the transformer like prose.

**Value of a skipped row.** 26.5 h / 544.0 M fed rows = 175 µs per row, i.e. 0.033-0.058 bits at 85-150 KB/h.

**Ceilings** (exact counts; transformer assumed worthless on these rows):

| class | where counted | rows | hours | ceiling |
|---|---|---:|---:|---:|
| all markup (templates 24.3 MB, tables 27.8 MB, link-only lines 42.2 MB, tags 15.3 MB raw) | raw page text (`markup_rows.py`) | ≤ 109.6 M (12.0 %) | ≤ 5.3 | ≤ 0.45-0.8 MB |
| trailing link blocks (categories + interwiki; the context restarts behind them) | stream (`tail_links.py`) | 8,311,553 | 0.405 | ≤ 34-61 KB |
| templates + table lines | stream (`stream_markup.py`) | 23,515,449 | 1.15 | ≤ 97-172 KB |
| tags | raw bound (re-encoded in the stream) | – | – | ≤ 63-111 KB |

**Marginal value of the transformer on template rows (L1, measured).**
* Build `10-tmplabst` (`exp/10-markup-gate@502b493`, `-DL1_TMPL_ABSTAIN=1`): inside templates the transformer is still
  fed (context intact) but its prediction is masked, as the leader's unarmed title-mask zone does.
* Compared with slot 02's exact 10 % control: **+9,120 B on 232,771 masked rows = 0.313 bits/row** at stream offset
  25.15 M (0.50 → 0.38 → 0.31 as the new mixer rows adapt). Job 18365096.
* That is 5-10× the value of the freed time.
* Skipping all template and table rows would cost about 920 KB for at most 172 KB of time. Tables and tags were not
  measured separately.

**Killed on paper.**
* Program-code size: packed programs 350 KB in all, already CM-packed; the last packer generation gave 18.7 KB.
  Realistic ceiling well under 100 KB.

## 6. Where this leaves slot 10

Four families are dead with measurements:
* computable numbers (exact bound);
* PRNG-frozen weights (CPU proxy, r = 0.89);
* page-tail link gating (exact bound);
* routing markup past the transformer (L1, 0.31 bits/row vs 0.06 break-even).

One family is open: cross-layer sharing (r ≈ 1.18-1.19). Its sign at real scale hinges on the slope that slot 08's
tying pilot and slot 05's p768 arm are measuring.

Pattern across everything I measured: in this entry the transformer is worth far more per row and per parameter
than the time or bytes it costs. Families that remove transformer work or unique parameters lose. What remains open
are families that give the transformer more information per row (context, fed rows) or more rows per hour (a faster
kernel: slot 08).

## 7. Cross-document context (released by the main line) — plain carry: negative (CPU proxy)

**Question.** Slot 03 showed that feeding the previous page's tail to the shipped model, which was never trained for
it, is worse. Is it still worse for a model *trained* without page resets, on the leader's similarity order?

**Proxy** (`xdoc_proxy.py`, jobs 18365595-600).
* Byte-level NoPE transformer, 6 × 128, window 512, 3 epochs on 8 MB of the coder stream (~2,000 pages).
* Scored in-sample, by position in the page.

**Result.** Carry is worse than reset.
* Overall: +0.007 / +0.012 bpc (two seeds).
* The whole loss sits within 512 bytes of a page start: +0.08 bits/byte (+0.16-0.20 in the first 64 bytes).
* A page-shuffled control gives the same gap (+0.008), so the similarity order adds nothing measurable.
* A clean restart is worth more than the neighbour's text.

**Caveats (weak).** Tiny model, NoPE, 512 window, 3 epochs; a 2,048-window RoPE model might use the neighbour better.

**Open.** A *selected* prompt from related pages, not a plain tail. The leader already does this as link context; its
own listed extensions (lower-case links: +9.3 % link-context tokens, 5,025 pages newly covered) are each about tens
of KB.

**Next on my list.**
* Inserted-row reallocation, ≤ 0.4 MB. L1 ablation per inserted class: if dropping a class costs less than its
  hours even with the distribution shift included, it is a gain without retraining.
* A semantic-retrieval input channel. Needs a package with SEMCACHE features and retraining (GPU); first falsifier is
  the complementarity of SEMCACHE and the transformer on dumped rows.

**Template-abstain L1 (§5), updated.** At 31.67 MB of stream: +19,081 B on 591,281 masked rows = 0.258 bits/row, still
4.5-8× break-even.

## 8. Family 4: inserted context rows, L1 per class — every class earns its time; link context is marginal

**Setup.**
* Switch `L1_DROP_FED` (`exp/10-markup-gate@31502b7`): a site's block is taken from its automaton as usual but not
  fed. Sites: 1 pre block, 2 post block, 4 link-context prefix, 8 page rows.
* One 10 % run of all four (job 18366098) against slot 02's control `02-abl10-sem/ctl`.
* Time: user-instruction deltas × the control's seconds per instruction. A fed-everything variant differs by
  +0.001 h, so the estimate is calibrated.

| dropped | Δ bytes @10 % | freed h | net @85 / @150 KB/h | what its hours buy (articles zone) |
|---|---:|---:|---:|---:|
| pre block | 0 | 0 | 0 | never fires |
| post block (synonyms, heading reminders, computed values) | +21,805 | 0.061 | −16.6 / −12.6 KB | ≈ 360 KB/h |
| link context | +11,839 | 0.132 | −0.6 / +8.0 KB | **≈ 88 KB/h** |
| page rows | +95,717 | 0.312 | −69 / −49 KB | > 300 KB/h |

**Reading.**
* No class can be dropped for a clear gain.
* Link context sits exactly at the margin. It is the cheapest source of transformer hours measured so far: about
  2.5 h over the full stream for about +180 KB, and less after retraining, since the measured cost includes the
  distribution shift.
* It is a candidate funding source if a use above about 90 KB/h is confirmed, for example slot 05's growth arms.

**Template-abstain final (§5).** At 10 %: +47,825 B on 1,407,525 rows = 0.272 bits/row.

## 9. State of my list (2026-11-20)

| # | family | status |
|---|---|---|
| 1 | cross-document carry | dead (CPU proxy) |
| 2 | SEMCACHE as a transformer input | ranked down: SEMCACHE's whole post-hoc value ≈ 0.6 MB; needs a package rebuild + full retraining |
| 3 | CPU-expert hints as transformer inputs | left to slot 09 |
| 4 | inserted-row reallocation | done: no gain; link context is the marginal hour source |
| 5 | summary-first page order | chain-rule-limited, < 0.2 MB, not run |
| 6 | per-document topic row | < 0.1 MB, not run |
| 7 | wider attention window | dead on paper |

Across seven families measured in this slot, every one that removes transformer rows, inputs or unique parameters
loses. Families that add information to the transformer without rows (cross-document carry) also lose. The
remaining levers are those of the main line: transformer capacity per byte (QAT, slot 04), capacity per hour
(slot 08's kernels) and growth funded by hours (slot 05). This slot's contribution there is a measured price list
of transformer hours:

| hour source | price |
|---|---:|
| link context | ≈ 88 KB/h |
| post block | ≈ 360 KB/h |
| page rows | > 300 KB/h |
| template rows (mask) | 0.27 bits/row ≈ 5× their time |
