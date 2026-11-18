fed rows 29,546,661: stream rows 24,537,084, inserted 5,009,577 (flag) / 5,009,577 (src < 0); MASKED 5,699,210; document starts 4,844; redirect-page rows 3,013,249; prior0 rows 4,669,546; reinjected 1,396,913; contributor 1,390,343; metadata prompt rows 2,674,933
scored rows (not MASKED, with a stream target): 23,847,451; of them stream rows 23,482,463, inserted rows 364,988

### documents (context restarts): 4,844; rows per document mean 6100, median 2426, p10 824, p25 1414, p75 5065, p90 11744, p99 115188, max 131038
inserted rows per document: mean 1034.2, median 220, p90 463; rows in front of the first stream row: mean 34.3, median 34, p90 39

| document length (fed rows) | documents | share of documents | share of fed rows | share of scored rows |
|---|---:|---:|---:|---:|
| 1 - 256 | 41 | 0.8 % | 0.0 % | 0.0 % |
| 257 - 1024 | 672 | 13.9 % | 1.5 % | 1.6 % |
| 1025 - 2048 | 1,317 | 27.2 % | 6.8 % | 7.6 % |
| 2049 - 4096 | 1,326 | 27.4 % | 12.8 % | 14.5 % |
| 4097 - 8192 | 764 | 15.8 % | 14.7 % | 17.1 % |
| 8193 - 32768 | 620 | 12.8 % | 30.7 % | 36.2 % |
| > 32768 | 104 | 2.1 % | 33.4 % | 23.0 % |

| rows of context in front of a scored row | scored rows, restart per document | with the previous document's last <= 2048 rows in front |
|---|---:|---:|
| fewer than 64 | 0.35 % | 0.00 % |
| fewer than 256 | 2.16 % | 0.01 % |
| fewer than 1024 | 15.86 % | 0.68 % |
| fewer than 2048 | 30.21 % | 4.63 % |
mean fill of the 2048-row window at scored rows: 84.7 %

### word-level units over the fed rows

| rows | count | U1: dictionary code = 1 unit | U2: + escape pairs | U3: + case marks | U4: + space in front of a word |
|---|---:|---:|---:|---:|---:|
| all fed rows | 29,546,661 | 25,169,911 (-14.8 %) | 25,073,326 (-15.1 %) | 22,714,196 (-23.1 %) | 19,522,275 (-33.9 %) |
| stream rows | 24,537,084 | 20,577,866 (-16.1 %) | 20,483,371 (-16.5 %) | 18,392,526 (-25.0 %) | 15,339,045 (-37.5 %) |
| inserted rows | 5,009,577 | 4,592,045 (-8.3 %) | 4,589,955 (-8.4 %) | 4,321,670 (-13.7 %) | 4,183,230 (-16.5 %) |
