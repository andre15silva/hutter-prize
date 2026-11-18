stream /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/03-anatomy/bed/censpruef_strom.bin: 501,062,281 B, 208 distinct byte values
page anchors: 243425 (last ends at 501,056,039, tail 6,242 B)

### (a) units by zone

| zone | stream bytes | U1 units | rows saved U1 | U2 | U3 | U4 | 1-B codes | 2-B codes | 3-B codes | bytes in codes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| metadata blocks (transformer off) | 13,023,914 | 12,869,026 | 1.2 % | 1.2 % | 1.2 % | 1.2 % | 4,150,221 | 82,130 | 6,312 | 33.3 % |
| text start (3 pseudo-articles) | 2,258,181 | 1,974,367 | 12.6 % | 12.7 % | 25.0 % | 26.8 % | 14,954 | 48,908 | 117,453 | 20.6 % |
| redirect block | 3,650,712 | 2,980,991 | 18.3 % | 18.7 % | 28.4 % | 35.6 % | 90,567 | 392,705 | 138,508 | 35.4 % |
| articles before the calendar block | 275,301,043 | 227,530,231 | 17.4 % | 18.3 % | 24.2 % | 42.3 % | 23,995,981 | 25,477,306 | 11,146,753 | 39.4 % |
| calendar block | 10,089,915 | 8,827,907 | 12.5 % | 14.1 % | 21.4 % | 30.5 % | 380,313 | 710,250 | 275,879 | 26.1 % |
| articles after the calendar block | 158,861,374 | 132,343,871 | 16.7 % | 17.9 % | 25.1 % | 42.3 % | 12,864,347 | 14,982,749 | 5,767,377 | 37.9 % |
| census pages | 21,739,412 | 18,165,666 | 16.4 % | 16.8 % | 24.7 % | 40.9 % | 1,610,126 | 2,095,062 | 739,342 | 36.9 % |
| image pages | 2,687,277 | 2,209,924 | 17.8 % | 17.9 % | 27.1 % | 39.8 % | 189,912 | 267,045 | 105,154 | 38.7 % |
| Wikipedia: pages | 9,148,404 | 7,779,873 | 15.0 % | 15.4 % | 22.5 % | 33.7 % | 494,513 | 745,379 | 311,576 | 31.9 % |
| disambiguation pages | 4,295,807 | 3,569,640 | 16.9 % | 18.1 % | 26.2 % | 40.4 % | 282,615 | 381,369 | 172,399 | 36.4 % |
| tail | 6,242 | 5,031 | 19.4 % | 19.4 % | 22.2 % | 42.1 % | 601 | 629 | 291 | 43.8 % |
| all text zones (transformer on) | 488,038,367 | 405,387,501 | 16.9 % | 17.9 % | 24.5 % | 41.7 % | 39,923,929 | 45,101,402 | 18,774,732 | 38.2 % |
| whole stream | 501,062,281 | 418,256,527 | 16.5 % | 17.5 % | 23.9 % | 40.7 % | 44,074,150 | 45,183,532 | 18,781,044 | 38.1 % |

Text zones: 488,038,367 bytes; 103,800,063 dictionary codes (38.5 % 1 B, 43.5 % 2 B, 18.1 % 3 B; mean 1.796 B) hold 38.2 % of the bytes; 4,733,960 escape pairs (1.9 % of bytes), 32,245,268 case marks (6.6 %), 83,914,861 spaces directly in front of a dictionary word (17.2 %); other single bytes 36.1 %.
bytes per U1 unit: 1 B 84.24 % of units, 2 B 11.13 %, 3 B 4.63 %; mean 1.2039 B/unit

### (b) documents by page anchors, rows = stream bytes only (no inserted rows)

172280 documents (3 text-start slots, the redirect run with the page behind it, 172276 pages), 172341 pieces after the cut at 2^17 rows; 488,032,125 bytes
piece length in rows: mean 2832, p10 90, p25 299, median 1145, p75 3154, p90 7182, p99 23191, max 131072
pieces with at most 256 rows: 23.0 % of pieces, 0.9 % of bytes
pieces with at most 1024 rows: 47.3 % of pieces, 6.0 % of bytes
pieces with at most 2048 rows: 64.6 % of pieces, 15.0 % of bytes
pieces with at most 4096 rows: 80.6 % of pieces, 31.5 % of bytes

| context rows in front of a byte | share of bytes, context restarts per document | share with the previous document's tail (<= 2048 rows) in front |
|---|---:|---:|
| fewer than 256 | 7.87 % | 0.72 % |
| fewer than 1024 | 25.05 % | 4.71 % |
| fewer than 2048 | 40.66 % | 12.31 % |
mean fill of the 2048-row window: 76.4 % with a restart per document, 94.8 % with the previous tail in front
