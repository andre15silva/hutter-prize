# Slot 08 (fresh explorer): speculative batching of transformer rows

Branch `exp/08-int-kernel` (worktree `$HP_WORK/wt/08`, code in `exp08/`, engine hook `TransformerOpt::bench_block`
in `compressor/src/tf1/opt/model_opt.*`). Evidence: `$HP_WORK/runs/e08/`. Jobs 18363787, 18363835, 18363838, 18364059
(about 0.6 core-hours in all).

## What
The transformer takes 26.5 of the 49.2 h. Its read rows run one at a time: each row streams the ~6 MB of int8
weight arenas from L3, so per-row matmuls are bandwidth-bound. The idea is to run several read rows as one block, so
the weights are streamed once per block. The rows after the first get drafted inputs (the PPMd argmax or the match
model's byte). Once those bytes are decoded, any rows behind a wrong draft are thrown away. If the block outputs are
bit-identical to single rows, both programs code exactly the same bits. The compressor can batch everything because
it knows every byte. The decompressor, which is the binding program, gets whatever the drafts allow.

Assumptions I did not make: that rows must run one at a time; that the shipped kernels are already at the
hardware limit; that a wrong draft costs nothing.

## How it was measured
1. **Bit-identity and C(n).** `bench_block` runs n read rows through the engine's block path with the full last
   layer and head (`zb_layers(..., kv_last=false)`) and no fast-weight head. It uses the shipped container and real
   fed rows from the full package, with their PPMd priors and side channels (`mkrows`). The test covers 3 regions
   (15/50/85 % of the stream), 20,000 rows each, 5 interleaved repetitions, pinned to one core of an EPYC 9534.
2. **Drafters.** `specsim` reads `zeilen.dump` and `ppmd-probs.float16`. Priors are indexed by `src`; I checked
   that `ppmd-bytes[src] == tok`. It computes exact draft correctness for every stream row: the match channel over
   the whole stream, and PPMd over 5 regions of 5 M rows each.
3. **Policies.** `costsim` replays passes on those traces with the measured C(n). A pass extends while the next
   draft's confidence is at or above τ, up to M rows. Each wasted row is also charged 5 % of a row for the PPMd and
   match run-ahead plus its undo. As a bound, the same replay is run with oracle stopping.

## Numbers
| quantity | value |
|---|---|
| bit-identity, block n = 2..16 vs single row vs shipped `step()` | 60,000 / 60,000 rows identical, max abs diff 0 |
| per-row cost C(n)/n, EPYC 9534 (3 regions) | n=2 0.835–0.841 · 4 0.783–0.790 · 8 0.768–0.777 · 16 0.755–0.765 |
| same, EPYC 7502 login-node smoke (3,000 rows) | n=2 0.874 · 4 0.825 · 8 0.818 · 16 0.918 |
| profile n=1 → 8 (ticks/row) | matmuls 300k → 181k; windowed attention 162k → 161k; KDA 81k → 77k; rest 28k → 29k |
| match drafter accuracy (whole stream) | 39.5 % of rows; class 15 (5.6 % of rows) 92 % |
| PPMd argmax accuracy (5 regions) | 53–61 %; at confidence ≥ 0.8: 32 % of rows, 95 % correct |
| best policy (PPMd conf ≥ 0.8, M = 8), 9534 curve | transformer read-row time ×0.909–0.926 (mean 0.916) |
| same, Zen 2 curve | ×0.934–0.947 |
| oracle stopping (M = 16) | ×0.83–0.85 |
| full batching (compressor only) | ×0.76 |

Attention and KDA are per-row compute and do not shrink in a block. The batched matmuls are close to their compute
floor, so better kernels cannot raise the ceiling much. I tried confidence that rewards the match and PPMd agreeing
(a third attempt), and it did not beat PPMd confidence alone.

## What it is worth
The decompressor would save 6–8 % of about 24 h of read-row transformer time, so **≈1.5–2.0 h**. That is worth
≈130–300 KB of S only if the hours are spent again at the measured 85–150 KB/h, for example on a bigger transformer
(slot 05). The row on the chart is credited 0, because it only frees time. The compressor could save ≈6 h, which is
of no use unless something compressor-only needs time (see slot 09's "paid once" note).

Confidence is moderate. Two things are not measured. First, the C(n) curve on Zen 3, the target machine: its L2 is
512 KB, and the Zen 2 curve suggests a smaller gain. Second, the real cost of running PPMd ahead and undoing it,
which I modelled as 5 % of a row per wasted row.

## What it would take to ship
* Engine: a read-block entry point (as in `bench_block`), and fast-weight head updates done per row after
  verification. The FW head reads only the per-row MLP codes, so it can run late.
* Coder: run PPMd, the match model and the row insertion ahead on drafted bytes, with checkpoint and undo. Keep the
  coder's per-bit models strictly in order (they only consume transformer rows). Run the compressor through exactly
  the same schedule, or batch it fully, since the outputs are bit-identical either way.
* Expected cost: several days of engineering plus an L3 run. Risk: the undo code in PPMd's 14 GB paged model.

## Next
* Measure C(n) on a Zen 3 host. Price the PPMd run-ahead with an L1 instrumented build.
* A cheaper stopping signal could close part of the gap to oracle stopping (×0.916 → ×0.84). One candidate is a
  small logistic model on PPMd confidence, match class and word position, trained offline on the traces.
* Plateau rule: three attempts (match drafter, PPMd drafter, agreement-aware confidence) plus the profile ceiling.
  I am leaving the family at this measured ceiling.
