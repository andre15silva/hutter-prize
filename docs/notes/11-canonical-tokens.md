# Slot 11 (fresh explorer): exact constraints on the next byte — canonical-token masking and its generalisations

**Verdict: negative, family closed.** The leader already exploits every exact constraint of its own stream format at
the bit level, and the models put almost no probability on what the format forbids. File-specific constraints
(byte values that never follow a context anywhere in enwik9) cost 3-4x more to transmit than they could save.

## The idea
The transformer is trained on the output of one deterministic transform (the word-coded "WRT" stream). Its softmax
still gives mass to byte values that the transform can never produce at that point. The decoder knows the history, so
it could zero that mass and renormalise at no cost in bytes. The gain per byte is -log2(1 - forbidden mass). A wider
version: any constraint that holds over the whole file ("value v never follows context c in enwik9"), shipped as side
information.

## What the leader already does (found after claiming)
`src/run_mode.h` (class `Gram`, the "grammar automaton") follows the dictionary-code grammar of the stream: lead and
continuation bytes of 1-3 byte code words (including the partly used last code group), case flags, escapes, UTF-8
continuation ranges, "a word spelled in letters that is already a short dictionary word must continue with a letter"
(`Kurz`), "no letters after a code word of a word shorter than 7 letters", the frozen 208-value alphabet. It has 43
mask classes. Bits whose value the mask fixes are **not coded** (`runner.cpp`, `e.ObserveKnownBit`). The
transformer's own distribution is not masked: the coder takes its bit probabilities as they are.
So what is left is (a) the forbidden mass on the bits the grammar does not fix, (b) PPMd's forbidden mass, and
(c) constraints the grammar does not know.

## Measurements (CPU, the entry's own int4/int8 inference engine, true PPMd priors and inserted rows)
Tools (branch `exp/11-canonical-tokens`, `harness/explore11/`):
* `gram_mask.cpp` runs the leader's `Gram` class unmodified (`#define private public`) over the coder stream
  (`runs/03-anatomy/bed/censpruef_strom.bin`) from the first package token (stream byte 13,023,914 = token 0 of the
  C40 package; checked byte for byte) and writes the mask id before every byte. 24.54 M bytes: 11,705 violations (the
  actual byte not allowed), **all within the first 1.21 M bytes** (text-start zone, where the coder uses its own
  separator coding instead of `Gram`), none in the 23.3 M bytes after. The evaluation uses token index >= 2.5 M only.
* `row_fixture11.py` = `harness/analysis/row_fixture.py` + a sidecar with each row's token-stream index.
* `row_mask_ce.cpp` replays the fixture rows through the engine (as `row_ce.cpp`). For each scored row it computes
  the cost of the target under the full distribution and under the masked one, both at byte level and **over only
  the bits the leader codes** (the bits the grammar fixes are skipped; the bit probability is the subtree mass).
  The same is computed for the PPMd prior row.

### 1. Grammar mask (jobs 18373978 smoke test, **18373984**: 3 samples x 300 documents, 4.40 M scored rows)
| sample | tf forbidden mass | tf byte-level gain | **tf gain on coded bits** | PPMd forbidden mass | PPMd gain on coded bits |
|---|---:|---:|---:|---:|---:|
| seed 1 | 2.11e-4 | 0.00035 | **0.000048** | 2.02e-3 | 0.00039 |
| seed 2 | 2.30e-4 | 0.00039 | **0.000044** | 2.03e-3 | 0.00035 |
| seed 3 | 2.19e-4 | 0.00037 | **0.000064** | 1.99e-3 | 0.00032 |

Bits per token. 0.000052 bits/token x 487.3 M / 8 = **3.2 KB** of transformer-alone cross-entropy (upper bound for
S; the mixer passes on less). The byte-level forbidden mass is real (2.2e-4, up to 2.2 % in the "letter only" class)
but the forced bits already remove almost all of it. PPMd leaks ten times more, but its gain on its own coded bits
is 0.00035 bits/token (21 KB if it passed on in full, which it does not: PPMd is one of ~600 mixer inputs and the
transformer's prior). Evidence: `runs/11/mask_eval_s{1,2,3}_300.txt`.

### 2. Constraints of the file, not of the format (jobs 18374008/9 in-sample, **18374063**, **18374106** whole file)
Successor sets: for every context of the previous k tokens, the set of tokens that ever follow it in the **whole**
token stream (488,038,367 tokens), intersected with the grammar mask. These are valid constraints for enwik9, but the
decoder has to be sent the table. Sample: 150 documents, 694,282 scored rows.

| order k | tf forbidden mass | tf gain on coded bits | tf-alone gain over the file | table (side info) | net |
|---|---:|---:|---:|---:|---:|
| 1 | 2.2e-4 | 0.000051 | 3 KB | (5 KB raw) | <= 0 |
| 2 | 5.4e-4 | 0.000588 | 47 KB | 194 KB | **-147 KB** |
| 3 | 3.8e-3 | 0.007657 | 599 KB | 2,410 KB | **-1.81 MB** |
| 4 | 2.1e-2 | 0.046851 | 3,376 KB | 11,804 KB | **-8.43 MB** |

Table cost = per context, log2(parent-set size) + log2 C(parent-set size, set size), the set coded as a subset of its
order-(k-1) set (order 1: of the 208 values). Gain and table were also split by the context's count in the file
(buckets of ceil(log2 n), `runs/11/fullsets_k{2,3,4}.txt`): **in every bucket of every order the table costs 2.5-4x
the transformer-alone gain**; the best subset of buckets nets +0.1 KB. A better table code could narrow the factor,
but the gain is an upper bound (transformer alone; the final mixer, whose PPMd and context models already exclude
successors never seen so far, passes on only part of it). The in-sample variant (sets from the 24.5 M-token
package only, an oracle) gave 0.00014-0.00019 (k=1) and 0.0051-0.0054 bits/token (k=2): those are what rare contexts
"know" about their own future, which is exactly what the table would have to pay for.

### 3. Side results (cheap, recorded as facts)
* **Coder precision (my family B), dead on paper:** the coder uses a 16-bit probability (`Encoder::Discretize`),
  and the leader's `floor_stage.h` already codes skipped bits at 32-bit precision. The 16-bit clamp costs at most
  -log2(65535/65536) = 2.2e-5 bits per coded bit: the stream has 501 M bytes = 4.0e9 bits, so <= 4.0e9 x 2.2e-5 / 8 = **<= 11 KB** in all.
* **Learning regret of the CPU models (family G), weak negative:** from slot 09's exact per-byte dump
  (`runs/09-dump10/09-dump/l1_dump.bin`, run 18364229), the final coder's gain over the transformer alone on
  transformer-live bytes is 2.7-6.3 % in every 2 MB window from 15 MB to 49.6 MB of the stream, with no upward
  trend (3.0 % at 15 MB, 2.7 % at 49 MB). The CPU models reach their steady benefit within the first few MB of
  articles, so shipping a warm-started state cannot buy much (weak: the dump covers only the first 10 %).
* **Where the bits go (prefix 15.5-49.6 MB, 34.1 M stream bytes, `runs/11/line_costs.tsv`, job 18374027):** by byte
  class, code-word bytes are 36.7 % of bytes and 65.6 % of the final bits (2.26 bits/byte); letters spelled out
  11.5 % / 13.7 % (1.52); digits 3.1 % / 3.5 % (1.43); spaces 20.6 % of bytes but 3.4 % of bits (0.21); markup
  characters 11.4 % / 4.9 %. By decoded line: prose 59.6 % of bytes / 67.6 % of bits (1.44 bits/byte), list lines
  24 % / 21 %, lines with URLs 6.6 % / 7.4 % (1.24-1.66), template parameters 4.5 % / 1.8 %. Interwiki and category
  lines hardly appear in the coder stream (the entry re-encodes them). The CPU models' gain over the transformer is
  largest on letters (-0.095 bits/byte) and code words (-0.075), near zero on spaces.

## What it would take to ship
Masking the transformer row before `ByteMixer::SetProbs` needs the grammar mask of the *next* byte at `Tf1Engine::Step`
time (the coder advances `Gram` after the byte's last bit, after `Step`), so a look-ahead copy of the small parser
state. Worth <= 3 KB; not recommended.

## What I would try next (not in this family)
The measurements say the leader's stream format is fully exploited and its models are calibrated on everything that
is structural. What remains is prediction of article text (prose 68 % of bits) by the transformer. None of my
untried families has a ceiling above ~0.1 MB except kNN-style retrieval, which SEMCACHE already occupies.
