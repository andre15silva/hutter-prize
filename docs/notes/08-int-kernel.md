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

---

# Family 5 (after the plateau switch): weight-tied (looped) layers

Code `exp/08-int-kernel@171d0d1`, `exp08/gpu/tie08/`: `tie08.py`, `rx7q_tie.py`, `arm08.sh`, `bind08.sh`,
`arms/full-{t2,u2}.env`.

**Idea.** The container is paid twice, but run time is paid once and is already at its limit. A layout in which
pairs of layers share their large matrices keeps the compute and removes bytes. I deliberately do not assume that
the shipped layers have anything in common.

**Exact arithmetic** (slot 03's per-tensor byte table; proxy ΔS = 0.93·ΔCE·N/8 + 2·ΔC):

| layout | params removed | container B removed | S removed | break-even ΔCE (bits/token) |
|---|---:|---:|---:|---:|
| T2M: MLPs of l and l+8 | 3,145,728 | 1,273,413 | 2.55 MB | 0.045 |
| T2: all large matrices of l and l+8 | 4,521,984 | 1,813,786 | 3.63 MB | 0.064 |
| T4: one 4-layer group, four times | 6,782,976 | 2,701,973 | 5.40 MB | 0.095 |

**Shipped layers are unrelated.** After greedy unit matching, partner MLPs reach a mean cosine of 0.15–0.16. That is
the level that greedy matching reaches on unrelated 192-d vectors; the mean |cos| of unmatched pairs is 0.058. The
other matrices have cosines of ±0.03. A tied model therefore cannot be cut out of the shipped one: it has to be
retrained, and its cost can only be measured by training.

**What a tied model should cost (estimate, not measured).** Published layer-sharing results put a 2× shared model
at roughly the quality of an untied model with 1.3–1.5× its unique parameters. That would be ~6.5 M here, against
9.3 M. A Kaplan-like exponent of 0.07 gives about +0.03 bits/token for that, below T2's 0.064. On this in-sample,
1000-epoch task, capacity is memorisation, so the true exponent is probably larger. Slot 05's C40 prune pilot cost
6× its break-even, although C40 exaggerates. The sign is genuinely open.

**Pilot (written, CPU-checked, not run).** There are two full-package arms on 4 GPUs. Both start from the same
aligned-average T2 state and run 28 epochs of upstream's b1 schedule, with evaluations at 0, 8 and the end. The `t2`
arm trains tied (`rx7q_tie.py`), and `u2` trains untied as the damage control. Total ≈ 19 GPU-h. The verdict is
ΔCE(t2 − u2) at the end, against 0.064. If the gap is larger, that is a strong negative, because the gap only grows
as the untied arm uses its capacity. If it is smaller, that is a weak positive, and the next step is a longer arm
(≈ 60–100 epochs) plus QAT, since the int4 gap of a tied model may differ. Submit:
```
bash $HP_WORK/wt/08/exp08/gpu/tie08/bind08.sh tie08-t2 $HP_WORK/wt/08/exp08/gpu/tie08/arms/full-t2.env
bash $HP_WORK/wt/08/exp08/gpu/tie08/bind08.sh tie08-u2 $HP_WORK/wt/08/exp08/gpu/tie08/arms/full-u2.env
sbatch -A $HP_ACCOUNT --gpus=4 -t 03:30:00 -J hp-gpu-08-t2 --export=ALL,SLOT=tie08-t2 harness/slurm/gpu_slot.sbatch
sbatch -A $HP_ACCOUNT --gpus=4 -t 03:30:00 -J hp-gpu-08-u2 --export=ALL,SLOT=tie08-u2 harness/slurm/gpu_slot.sbatch
```
**Engine side, if it ever passes.** The C++ engine can point two layers at one arena with no run-time change, and the
container writer must store each tied tensor once. The L3 footprint halves, which may make the per-row matmuls
somewhat faster.

---

# Family 8 (word-level units): bits by row class (CPU, exact engine)

`exp/08-int-kernel@c0143c5` (`exp08/bench_bits.cpp`, `exp08/rowclass.py`), job 18364403. The run uses the shipped
engine on 5 regions × 100,000 real fed rows with true priors, 407,155 scored stream rows. The bits are the
transformer's alone. Code continuation bytes are 14.4 % of rows but carry **19.8 % of the bits (1.76 bits/row)**,
because the lead byte only selects a block of codes. So a one-row-per-code model must still predict that
information, through a factorised sub-head; a flat ~55k-entry int4 head would cost ≈ 5 MB of container, paid
twice. Spaces directly before a code are the cheap rows: 11.5 % of rows, 1.5 % of bits, 0.17 bits/row. Code lead
bytes take 17.9 % of rows and 39.0 % of bits. Case marks take 6.6 % / 2.9 %. Nothing here kills family 8 or makes it
cheap: it remains a retrain-from-scratch lever whose value is the 17–41 % of rows it would free (slot 03).

## Family 5 result (jobs 18364376 / 18364378): negative
| eval | t2 tied (4.76 M unique) | u2 untied (9.29 M) | t2 − u2 |
|---|---:|---:|---:|
| eval0 | 7.885 | 7.885 | 0 |
| epoch 8 | 1.5943 | 1.5246 | +0.0697 |
| epoch 28 | 1.5311 | 1.4484 | **+0.0827** |

The break-even for T2 is +0.064, and the gap was already above it at epoch 8 and grew by epoch 28. Proxy ΔS =
+1.06 MB, i.e. worse, and the converged cost is larger still. In this memorising regime a unique parameter is
worth more than the compute it rides on. I am not proposing T2M (MLP-only): it would need a gap below 0.045 while
removing 70 % of T2's bytes. Family 5 is closed.

---

# Next family: hashed n-gram memory (unique parameters at ~zero compute), pilot scripted

`exp/08-int-kernel@02eb970`, `exp08/gpu/hnm08/`. Two hashed tables on the input row: a 3-gram table and a 5-gram
table, K = 2^16 × D = 16 each. A zero-initialised 32→192 projection keeps the start state function-preserving.
That is 2.1 M new parameters, about 0.96 MB of container (estimate), so break-even is ≈ −0.034 bits/token. The
run-time cost is under 0.1 % and the RAM cost is 2 MB. The CPU check passed (job 18365817). The pilot is one arm
with the recovery run's cfg, changing only the init and stop_at = 16, so the recovery run is the matched control.
Cost is ≈ 11 GPU-h.

## Hashed n-gram memory result (job 18365839): negative
At epoch 4 the arm is +0.00159 bits/token against the recovery run, and at epoch 16 it is +0.00152, i.e. slightly
worse at both points and not closing. Paying for its ≈ 0.96 MB of container needed −0.034. Short-context lookup
memory adds nothing on top of the PPMd prior input and the predecessor embeddings. The value of unique parameters
seen in the tying arm comes from computation in the layers. I did not script the 2^18 arm, and the family is
closed.
