# q4_rows.py on the full dump run (job 18344657)

fed rows 543,832,785: stream rows 487,865,904, inserted 55,966,881 (flag) / 55,966,881 (src < 0); MASKED 56,534,277; document starts 172,459; redirect-page rows 3,013,249; prior0 rows 55,293,084; reinjected 3,568,093; contributor 2,970,154; metadata prompt rows 9,330,804
scored rows (not MASKED, with a stream target): 487,298,508; of them stream rows 485,929,276, inserted rows 1,369,232

### documents (context restarts): 172,459; rows per document mean 3153, median 1411, p10 381, p25 580, p75 3480, p90 7601, p99 24047, max 131038
inserted rows per document: mean 324.5, median 320, p90 508; rows in front of the first stream row: mean 39.6, median 36, p90 57

| document length (fed rows) | documents | share of documents | share of fed rows | share of scored rows |
|---|---:|---:|---:|---:|
| 1 - 256 | 11,650 | 6.8 % | 0.4 % | 0.3 % |
| 257 - 1024 | 58,764 | 34.1 % | 6.5 % | 3.9 % |
| 1025 - 2048 | 34,593 | 20.1 % | 9.4 % | 8.5 % |
| 2049 - 4096 | 30,879 | 17.9 % | 16.5 % | 16.5 % |
| 4097 - 8192 | 21,003 | 12.2 % | 22.1 % | 23.0 % |
| 8193 - 32768 | 14,920 | 8.7 % | 38.5 % | 41.4 % |
| > 32768 | 650 | 0.4 % | 6.6 % | 6.4 % |

| rows of context in front of a scored row | scored rows, restart per document | with the previous document's last <= 2048 rows in front |
|---|---:|---:|
| fewer than 64 | 0.47 % | 0.00 % |
| fewer than 256 | 2.27 % | 0.09 % |
| fewer than 1024 | 19.87 % | 1.95 % |
| fewer than 2048 | 36.90 % | 8.47 % |
mean fill of the 2048-row window at scored rows: 81.2 %

### word-level units over the fed rows

| rows | count | U1: dictionary code = 1 unit | U2: + escape pairs | U3: + case marks | U4: + space in front of a word |
|---|---:|---:|---:|---:|---:|
| all fed rows | 543,832,785 | 453,783,226 (-16.6 %) | 448,828,667 (-17.5 %) | 412,552,399 (-24.1 %) | 322,532,091 (-40.7 %) |
| stream rows | 487,865,904 | 405,215,049 (-16.9 %) | 400,481,089 (-17.9 %) | 368,235,843 (-24.5 %) | 284,322,319 (-41.7 %) |
| inserted rows | 55,966,881 | 48,568,177 (-13.2 %) | 48,347,578 (-13.6 %) | 44,316,556 (-20.8 %) | 38,209,772 (-31.7 %) |
