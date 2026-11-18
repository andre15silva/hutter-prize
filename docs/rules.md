# Hutter Prize rules as they apply to this project

Source: <http://prize.hutter1.net/hrules.htm> and <http://prize.hutter1.net/> (fetched 2026-11-18;
the site only serves plain `http`, the `https` certificate is expired). Operational detail as applied by
the committee is in [community.md](community.md).

## Task
Losslessly compress `enwik9` (exactly 1,000,000,000 bytes, the first 10^9 bytes of the English
Wikipedia XML dump of 3 March 2006; sha256 `159b8535…3744bc`).

## Score
`S = size(comp9) + size(archive9)` plus the length of any command-line/compile options.

* `comp9` reads `enwik9` and writes `archive9`; `archive9` run with no input reproduces `enwik9`.
* Alternative form: `S = size(comp9a) + 2·size(decomp9) + size(archive9.bhm)`, with the 2× reduced to
  1× if compressor and decompressor are the same program.
* Consequence: **anything embedded in the programs (pretrained weights, dictionaries) counts twice.**

## Limits (each program)
* One CPU core, no GPU.
* Less than `70'000 / T` hours, `T` = Geekbench 5 single-core score of the test machine
  (≈ 49–54 h on the machines used so far).
* At most 10 GB RAM and 100 GB of temporary disk.
* Windows or Linux x86, no input from other sources (files, network, dictionaries).
* Offline computation used to *design* the programs (e.g. GPU pretraining of weights on enwik9)
  is not limited — but its result ships inside the programs and is paid for in `S`.

## Award
* A new record must improve on the previous record `L` by at least 1 %.
* Award = 500'000 € × (1 − S/L). Submissions are handled in order of submission; 30-day public
  comment period; documented source under an OSI licence is required.

## Numbers that matter today (2026-11-18)
| what | S (bytes) | status |
|---|---:|---|
| fx2-cmix-transformer (V. Ivanov, 24 Jul 2026) | 100,424,672 | official awarded record `L` on the prize page |
| cmix-neif-beehive (V. Malinovskii, 23 Oct 2026) | 94,705,591 | pending |
| **cmix-neif 2.0 (M. Wölk, 30 Oct 2026)** | **93,388,956** | **pending, best valid entry — the number to beat** |
| 1 % below cmix-neif 2.0 | 92,455,066 | minimum for an award if neif 2.0 becomes `L` |
