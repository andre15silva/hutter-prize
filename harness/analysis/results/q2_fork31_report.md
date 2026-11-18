597 tensors; unit order differs in 92 of the groups; smallest matched row similarity -0.0000

### int4 weights: 9,241,392 in 155 tensors
changed: 47.49 %; zeros 25.97 % -> 45.94 %; off the {0,2,4,7} set 16.78 % -> 0.16 %; all-zero rows 101 -> 101
value histogram old (q=-7..7, %): 4.88 2.29 2.85 6.68 3.00 17.28 0.12 25.97 0.12 16.98 3.20 6.59 2.90 2.29 4.83
value histogram new (q=-7..7, %): 2.94 0.02 0.02 9.12 0.03 14.96 0.02 45.94 0.02 14.85 0.03 9.12 0.02 0.02 2.92
order-0 entropy of all int4 symbols: 3.1988 -> 2.2823 bits/weight

transitions by magnitude, per cent of all weights (rows: old |q| 0..7, columns: new |q| 0..7; sign flips: 0.0000 %)
| old \ new | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 25.95 | 0.00 | 0.01 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 |
| 1 | 0.18 | 0.04 | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 2 | 18.03 | 0.00 | 16.23 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 3 | 0.77 | 0.00 | 4.96 | 0.05 | 0.42 | 0.00 | 0.00 | 0.00 |
| 4 | 0.77 | 0.00 | 7.32 | 0.00 | 5.18 | 0.00 | 0.00 | 0.00 |
| 5 | 0.15 | 0.00 | 0.87 | 0.00 | 4.55 | 0.04 | 0.00 | 0.14 |
| 6 | 0.05 | 0.00 | 0.24 | 0.00 | 3.55 | 0.00 | 0.03 | 0.72 |
| 7 | 0.05 | 0.00 | 0.14 | 0.00 | 4.53 | 0.00 | 0.00 | 4.99 |

|new - old| in quantiser steps, per cent of weights: 0: 52.513 1: 10.859 2: 29.054 3: 6.171 4: 1.015 5: 0.286 6: 0.052 7: 0.049

### relative change of the effective weights (q x row scale), Frobenius, by category

| category | weights | changed | zeros old -> new | rel. error | norm ratio | cosine |
|---|---:|---:|---:|---:|---:|---:|
| MLP up (1024x192) | 3,145,728 | 69.0 % | 25.1 -> 52.5 % | 0.356 | 0.978 | 0.9355 |
| MLP down (192x1024) | 3,145,728 | 50.0 % | 26.2 -> 54.2 % | 0.476 | 0.900 | 0.8778 |
| KDA q/k/v/o projections | 1,769,472 | 18.2 % | 27.5 -> 28.6 % | 0.188 | 1.002 | 0.9818 |
| KDA gate bottlenecks (forget/output, up+down) | 589,824 | 35.4 % | 25.2 -> 38.4 % | 0.334 | 0.983 | 0.9429 |
| attn q/k/v/o projections | 393,216 | 17.2 % | 29.0 -> 29.9 % | 0.152 | 1.004 | 0.9877 |
| value embeddings (4 tables) | 53,248 | 24.3 % | 23.4 -> 24.5 % | 0.249 | 1.013 | 0.9690 |
| token embedding | 41,472 | 31.8 % | 19.8 -> 21.1 % | 0.229 | 1.014 | 0.9743 |
| prior embedding (PPMd distribution in) | 39,936 | 30.0 % | 17.0 -> 18.0 % | 0.233 | 1.016 | 0.9735 |
| output head (unembedding) | 39,936 | 0.0 % | 12.6 -> 12.6 % | 0.000 | 1.000 | 1.0000 |
| preceding-token channel (table + projection) | 13,088 | 35.1 % | 19.3 -> 23.4 % | 0.250 | 1.014 | 0.9687 |
| match channel (table + projection) | 9,744 | 29.2 % | 32.4 -> 36.4 % | 0.268 | 1.017 | 0.9647 |

per-tensor relative error of the effective int4 weights: min 0.000, median 0.297, max 0.550
row scales (bf16): 155 tensors, 39,355 values, changed 98.3 %, largest relative change 1.0000, mean 0.32749
activation-quantiser scales: 160 tensors, 168 values, changed 0.0 %, largest relative change 0.0000, mean 0.00000
f32 tensors: 123 tensors, 44,236 values, changed 91.3 %, largest relative change 1871553018065161549048560340874725163008.0000, mean 103328374088203114410839415902437376.00000
unchanged tensors: 177 of 597 (e.g. embedding.last_projection.quantize_activation.scale, embedding.match_projection.quantize_activation.scale, prior_embedding.quantize_activation.scale, blocks.0.attention.query_projection.quantize_activation.scale, blocks.0.attention.key_projection.quantize_activation.scale, blocks.0.attention.value_projection.quantize_activation.scale)

the other weights in the unchanged 2.0 NP2 format: /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/03-anatomy/q2/c31_shipped.np2.c5, 2575055 B (shipped 2.0 weights: 3,744,629 B), sha256 0acdd3f61763ff2fd02afc388c8e47a0af717fcaf11c893f47a22f2cce6c43e3, read back identical
