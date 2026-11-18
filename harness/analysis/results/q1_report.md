
### Ledger by category (file 3744629 B; sum of the lines 3744629.000 B)

| category | tensors | parameters | coded bytes | share | bits/param | exact zeros |
|---|---:|---:|---:|---:|---:|---:|
| MLP up (1024x192) | 16 | 3,145,728 | 1,284,410.1 | 34.30 % | 3.266 | 25.1 % |
| MLP down (192x1024) | 16 | 3,145,728 | 1,227,987.0 | 32.79 % | 3.123 | 26.2 % |
| KDA q/k/v/o projections | 48 | 1,769,472 | 689,612.5 | 18.42 % | 3.118 | 27.5 % |
| KDA gate bottlenecks (forget/output, up+down) | 48 | 589,824 | 229,386.6 | 6.13 % | 3.111 | 25.2 % |
| attn q/k/v/o projections | 16 | 393,216 | 151,380.9 | 4.04 % | 3.080 | 29.0 % |
| KDA small f32 tensors (convolutions, dt_bias, beta, decay, norm gate, VE coeff) | 84 | 37,668 | 50,927.8 | 1.36 % | 10.816 |  |
| row scales (bf16, one per int4 row) | 155 | 39,355 | 34,713.9 | 0.93 % | 7.057 |  |
| value embeddings (4 tables) | 4 | 53,248 | 21,707.7 | 0.58 % | 3.261 | 23.4 % |
| output head (unembedding) | 1 | 39,936 | 18,890.0 | 0.50 % | 3.784 | 12.6 % |
| token embedding | 1 | 41,472 | 18,165.8 | 0.49 % | 3.504 | 19.8 % |
| prior embedding (PPMd distribution in) | 1 | 39,936 | 17,491.0 | 0.47 % | 3.504 | 17.0 % |
| attention-residual pseudo-queries (q_mix/q_mlp/q_final) | 33 | 6,336 | 8,364.9 | 0.22 % | 10.562 |  |
| preceding-token channel (table + projection) | 2 | 13,088 | 5,800.7 | 0.15 % | 3.546 | 19.3 % |
| match channel (table + projection) | 2 | 9,744 | 3,774.9 | 0.10 % | 3.099 | 32.4 % |
| prior-logit mixing head | 1 | 192 | 281.3 | 0.01 % | 11.722 |  |
| activation-quantiser scales | 160 | 168 | 199.6 | 0.01 % | 9.506 |  |
| RoPE inv_freq + config (tables recomputed) | 5 | 59 | 181.7 | 0.00 % | 24.641 |  |
| attn small f32 tensors (convolutions, dt_bias, beta, decay, norm gate, VE coeff) | 4 | 8 | 32.3 | 0.00 % | 32.296 |  |
| tensor names + metadata (597 heads) | | | 1,638.1 | 0.04 % | | |
| container header | | | 24.0 | 0.00 % | | |
| coder termination, streams A + B | | | 7.2 | 0.00 % | | |
| bits-back credit: stream-B bytes carried by the unit order (K) | | | -20,349.0 | -0.54 % | | |
| **total** | 597 | 9,325,178 | **3,744,629.0** | 100 % | 3.212 | |

### Ledger by layer (coded value bytes; heads, header and the K credit excluded)

| block | type | q/k/v/o proj | gates | MLP up | MLP down | f32 + misc | row scales | total | params | bits/param |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| - | outside blocks | 0 | 0 | 0 | 0 | 86,300 | 2,730 | 89,030 | 200,138 | 3.559 |
| 0 | KDA | 56,199 | 18,955 | 83,266 | 81,265 | 4,695 | 2,489 | 246,869 | 595,853 | 3.314 |
| 1 | KDA | 58,473 | 19,464 | 82,276 | 79,213 | 4,853 | 2,068 | 246,347 | 595,853 | 3.307 |
| 2 | KDA | 56,949 | 19,151 | 78,949 | 75,120 | 4,816 | 2,257 | 237,242 | 595,853 | 3.185 |
| 3 | attention | 38,050 | 0 | 79,629 | 77,676 | 543 | 1,494 | 197,393 | 493,645 | 3.199 |
| 4 | KDA | 59,188 | 19,246 | 77,799 | 75,041 | 4,723 | 2,164 | 238,161 | 595,853 | 3.198 |
| 5 | KDA | 57,896 | 19,185 | 78,794 | 75,543 | 4,742 | 2,119 | 238,280 | 595,853 | 3.199 |
| 6 | KDA | 58,424 | 18,809 | 76,972 | 71,702 | 4,772 | 2,220 | 232,899 | 595,853 | 3.127 |
| 7 | attention | 38,251 | 0 | 78,393 | 74,870 | 536 | 1,514 | 193,564 | 493,645 | 3.137 |
| 8 | KDA | 58,548 | 19,239 | 80,236 | 78,045 | 4,782 | 2,201 | 243,052 | 595,853 | 3.263 |
| 9 | KDA | 57,284 | 19,342 | 81,201 | 78,481 | 4,706 | 2,136 | 243,151 | 595,853 | 3.265 |
| 10 | KDA | 56,118 | 18,438 | 80,853 | 78,307 | 4,756 | 2,075 | 240,547 | 595,853 | 3.230 |
| 11 | attention | 38,605 | 0 | 80,094 | 75,592 | 529 | 1,404 | 196,224 | 493,645 | 3.180 |
| 12 | KDA | 56,935 | 19,303 | 82,065 | 78,998 | 4,749 | 2,130 | 244,180 | 595,853 | 3.278 |
| 13 | KDA | 56,735 | 18,877 | 82,099 | 77,494 | 4,734 | 2,048 | 241,986 | 595,853 | 3.249 |
| 14 | KDA | 56,863 | 19,377 | 80,719 | 74,782 | 4,753 | 2,196 | 238,690 | 595,853 | 3.205 |
| 15 | attention | 36,475 | 0 | 81,065 | 75,860 | 828 | 1,469 | 195,696 | 493,837 | 3.170 |

### int4 symbols: 9,241,392 weights in 155 tensors, 39,355 rows (101 all-zero, 0 with max|q|=1, 4 with max|q| in 2..3)

| model of the int4 symbols | bytes | bits/weight | vs shipped |
|---|---:|---:|---:|
| shipped coder (24 width-bucket trees, adaptive, shared by all tensors of a stream) — measured | 3,668,607 | 3.1758 | +0 |
| same contexts, static entropy per bucket and tensor (ideal, no model cost) | 3,657,864 | 3.1665 | -10743 |
| same contexts, static entropy per bucket, one table for all tensors | 3,671,451 | 3.1783 | +2843 |
| order-0, one static table for all tensors | 3,695,225 | 3.1988 | +26618 |
| order-0, static table per tensor (no model cost) | 3,673,329 | 3.1799 | +4722 |
| order-0, adaptive (KT) per tensor | 3,675,035 | 3.1814 | +6428 |
| order-0, static table per row (no model cost: not realisable) | 3,601,817 | 3.1180 | -66790 |
| order-0, adaptive (KT) per row | 3,782,461 | 3.2744 | +113854 |
| order-0, static table per column (no model cost: not realisable) | 3,613,205 | 3.1278 | -55402 |
| order-0, adaptive (KT) per column | 3,793,097 | 3.2836 | +124490 |
| fixed 4 bits per weight | 4,620,696 | 4.0000 | +952089 |
| log2(15) bits per weight | 4,513,138 | 3.9069 | +844531 |

Value histogram of all int4 weights (q = -7..7), per cent: 4.88 2.29 2.85 6.68 3.00 17.28 0.12 25.97 0.12 16.98 3.20 6.59 2.90 2.29 4.83
exact zeros: 25.97 %; |q|=1: 0.24 %; |q|>=5: 20.05 %; |q|=7: 9.71 %

Non-int4 payload: 83,786 parameters, 94,702 B coded (9.04 bits/param); of which f32hc 59,574 B / 44,196 params, bf16c row scales 34,714 B / 39,355 params
groups carrying the bits-back bytes: 92 groups, capacity 162799.7 bits = K 20349 B
