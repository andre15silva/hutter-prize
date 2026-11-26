# Slot 76 (fresh explorer): the program bytes that are not weights

**Claimed 2026-11-26.**

## Approach
S counts every byte of `comp9` and of `archive9`, not only the weight container. From the facts in the prompt,
comp9 = S − archive = 93,388,956 − 89,346,392 = 4,042,564 B, of which the container is 3,744,629 B, so ≈ 298 KB of
comp9 is not weights; archive9 holds a second program (the decompressor) whose non-weight size is unknown.
Together ≈ 0.5–0.6 MB of S is code, tables, libraries and format overhead. This family asks how much of that is
needed: dead code and unused models, statically linked library bloat (libstdc++/iostream/locale), data tables that
could be computed, the submission form the rules allow (`comp9` may be a zip of source + makefile; the
self-extracting archive may carry a smaller stub that decodes the rest), and coding the program text with a
stronger model than a generic packer.

Ceiling arithmetic: if ≈ 300 KB per copy and 50–75 % is removable or recodable without changing a single coded bit,
the gain is 0.30–0.45 MB of S at zero run-time and zero bits cost. Every byte saved here is exact (no proxy).

## What I deliberately do not assume
* That the shipped program is near its minimum because a packer was tuned (slot 11 measured packer/flags only).
* That the submission must be an ELF binary rather than a source zip, or that both programs must have the same form.
* That code size is negligible next to the weights.

## Falsifying experiment (first, ≤ 1 CPU-h)
Byte census of the leader's comp9 and archive9 (what is code, what is data, what is library, what is container,
what is headers/padding), then a strip/dead-code/minify prototype. **Kill line:** if the non-weight bytes of both
programs together are < 300 KB, or the first prototype removes < 50 KB of S without changing the coded bits, the
family is below the bar and I move on.

## Untried families (my list, written before reading the board)
1. (this) program bytes. 2. Rules: weights counted once — killed by reading hrules.htm (comp9a = decomp9 still 2×).
3. comp9 regenerates weights by CPU training — dead by FLOP arithmetic. 4. Zero-byte online-trained second neural model
bought with freed hours (≈ 0.36 MB ceiling, weak prior). 5. Exact batched (teacher-forced) transformer in the encoder
only, freeing compressor hours for encoder-side buyers. 6. Coding the raw byte stream (CM in its strongest regime) with
the transformer's code-level predictions marginalised onto raw bytes. 7. Skeleton-first coding order. 8. Infini-gram over
the decoded history on the temp disk as a mixer input.

## Status 2026-11-26T12:45Z: closed, nothing at or above the bar
* Family 1 (program bytes): killed by reading. Slot 11 round 2 (`docs/notes/11-round2.md` §C) already has the exact
  census: 395 KB of programs in S, packer beats paq8px, ≤ 16 KB reachable. My collision (the prompt's one-liner
  understated it).
* Family 2 (cross-page list items: forward-link lead rows for list lines whose target is coded earlier): exact count,
  job 18484717. Covered lines hold ≈ 1.1 MB of payload, descriptions ≈ 0.6 MB; realistic 0.06–0.15 MB before run time,
  and it is a new inserted-row class (slot 54's family). Killed.
* Families 3–8 of the list: dead by reading/arithmetic (see `docs/notes/76-program-bytes.md`).
