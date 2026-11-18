C40 check: doc-rows.int64 of the package (4844 documents) EQUALS the bit2 + 2^17 construction (4844 documents, 0 cuts)
fed rows 543,832,784, documents 172,458 (cuts at 2^17 rows: 0), scored rows 487,298,491 (published: 487,298,491), documents without closing token 18

#### Document lengths (fed rows: stream rows + inserted prompt rows; 2,048 = attention window)

documents: 172,458; fed rows per document mean 3153, p10 381, p25 580, median 1411, p75 3480, p90 7601, p99 24047, max 131038
stream rows per document: mean 2829, median 1144; inserted rows per document: mean 325, median 320

| document length (fed rows) | documents | share of documents | share of fed rows | share of scored rows |
|---|---:|---:|---:|---:|
| 1 - 256 | 11,649 | 6.8 % | 0.4 % | 0.3 % |
| 257 - 512 | 24,146 | 14.0 % | 1.9 % | 0.7 % |
| 513 - 1024 | 34,618 | 20.1 % | 4.6 % | 3.1 % |
| 1025 - 2048 | 34,593 | 20.1 % | 9.4 % | 8.5 % |
| 2049 - 4096 | 30,879 | 17.9 % | 16.5 % | 16.5 % |
| 4097 - 8192 | 21,003 | 12.2 % | 22.1 % | 23.0 % |
| 8193 - 32768 | 14,920 | 8.7 % | 38.5 % | 41.4 % |
| > 32768 | 650 | 0.4 % | 6.6 % | 6.4 % |

| zone | documents | median fed rows | docs <= 2,048 rows | scored rows | share of all scored |
|---|---:|---:|---:|---:|---:|
| text start (3 pseudo-articles) | 25 | 131004 | 0.0 % | 1,563,724 | 0.3 % |
| redirect block | 134 | 34060 | 29.1 % | 3,650,916 | 0.7 % |
| articles before the calendar block | 72,081 | 2379 | 44.4 % | 275,300,794 | 56.5 % |
| calendar block | 3,417 | 1418 | 67.9 % | 10,089,915 | 2.1 % |
| articles after the calendar block | 37,523 | 2565 | 41.4 % | 158,861,373 | 32.6 % |
| census pages | 36,519 | 589 | 90.9 % | 21,739,412 | 4.5 % |
| image pages | 13,908 | 187 | 100.0 % | 2,645,553 | 0.5 % |
| Wikipedia: pages | 925 | 3075 | 40.9 % | 9,144,755 | 1.9 % |
| disambiguation pages | 7,925 | 647 | 96.3 % | 4,295,807 | 0.9 % |
| tail | 1 | 6261 | 0.0 % | 6,242 | 0.0 % |

#### Scored positions by context length in front of them (fed rows of the own document, + last P rows of the previous document)

| prefix P | context < 256 | < 512 | < 1,024 | < 2,048 | mean window fill |
|---|---:|---:|---:|---:|---:|
| none (as trained) | 2.27 % | 8.09 % | 19.87 % | 36.90 % | 81.2 % |
| last 512 rows | 0.09 % | 0.40 % | 8.30 % | 29.34 % | 89.4 % |
| last 1024 rows | 0.09 % | 0.40 % | 1.95 % | 20.97 % | 94.5 % |
| last 2048 rows | 0.09 % | 0.40 % | 1.95 % | 8.47 % | 97.2 % |

by zone (share of the zone's scored rows; P = 0 / 1,024):

| zone | scored rows | < 256 | < 512 | < 1,024 | < 2,048 | fill | < 2,048 with P = 512 | with P = 1,024 | fill P = 1,024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| text start (3 pseudo-articles) | 1,563,724 | 0.2 % | 0.4 % | 0.8 % | 1.7 % | 99.2 % | 1.3 % | 0.9 % | 99.7 % |
| redirect block | 3,650,916 | 0.4 % | 0.8 % | 1.6 % | 3.1 % | 98.4 % | 2.4 % | 1.7 % | 99.5 % |
| articles before the calendar block | 275,300,794 | 2.1 % | 7.8 % | 19.1 % | 36.6 % | 81.7 % | 28.7 % | 20.1 % | 95.1 % |
| calendar block | 10,089,915 | 0.5 % | 8.1 % | 24.5 % | 41.3 % | 78.2 % | 35.0 % | 24.6 % | 95.2 % |
| articles after the calendar block | 158,861,373 | 1.6 % | 6.5 % | 16.9 % | 33.4 % | 83.7 % | 25.9 % | 17.6 % | 95.9 % |
| census pages | 21,739,412 | 1.7 % | 11.0 % | 37.9 % | 63.2 % | 66.7 % | 53.8 % | 43.5 % | 87.4 % |
| image pages | 2,645,553 | 65.2 % | 91.8 % | 99.4 % | 99.9 % | 11.4 % | 99.9 % | 99.9 % | 27.8 % |
| Wikipedia: pages | 9,144,755 | 1.4 % | 3.3 % | 7.1 % | 13.7 % | 93.1 % | 10.6 % | 7.5 % | 97.9 % |
| disambiguation pages | 4,295,807 | 8.3 % | 37.9 % | 75.2 % | 93.7 % | 38.4 % | 88.7 % | 82.8 % | 69.0 % |
| tail | 6,242 | 4.0 % | 8.1 % | 16.3 % | 32.7 % | 83.7 % | 27.0 % | 27.0 % | 88.9 % |

#### Word types shared with other pages (pages behind the redirect block; dictionary codes only)

172,277 pages, 102,995,447 dictionary-word tokens, 38,302,138 (page, type) pairs = first occurrences of a type in its page (37.2 % of word tokens are first occurrences); 54,810 distinct types; 'rare' = document frequency < 1 % of pages (27.3 % of first occurrences)

| other context | share of a page's types found there, pooled | mean over pages | rare types, pooled |
|---|---:|---:|---:|
| previous page | 24.9 % | 36.5 % | 7.8 % |
| last 1,024 B of the previous page | 11.9 % | 27.8 % | 3.0 % |
| last 512 B of the previous page | 8.0 % | 23.3 % | 1.9 % |
| page 2 before | 23.9 % | 35.2 % | 6.9 % |
| page 10 before | 22.2 % | 33.0 % | 5.6 % |
| page 100 before | 19.3 % | 29.4 % | 3.3 % |
| random earlier page (uniform over pages behind the redirect block) | 14.5 % | 24.5 % | 0.6 % |
| last 1,024 B of a random earlier page | 7.7 % | 17.2 % | 0.2 % |
