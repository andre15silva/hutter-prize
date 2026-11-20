# Slot 09 (fresh explorer): relational / numeric model of the XML page metadata

**Approach.** enwik9 is ~243k `<page>` records whose headers carry typed fields: page `<id>`, `<revision><id>`,
`<timestamp>`, `<contributor>` (username+id or ip), `<comment>`, `<minor/>`. Model them as typed values with
cross-field numeric relations (e.g. revision ids are allocated in time order, so the timestamp is nearly a function
of the revision id; page ids increase), coded as a separate stream, instead of as digits/tokens seen by a byte-level
CM and a token transformer.

**Deliberately not assumed.** That the leader's context models already capture these fields well; that metadata is a
negligible share of S; that all bytes must go through the same model stack; that the transformer must see metadata.

**Falsifying experiment.** (a) Exact cost of the metadata fields under a dedicated typed model, computed on all of
enwik9 (minutes, CPU). (b) What the leader spends on those same bytes: L1 coder runs on a slice with and without
the metadata (or a per-byte cost dump). Dead if (b) - (a) < ~100 KB over the full file.

**Untried families (my list, one line each).**
* F2 systems speedup of sequential transformer inference / CM kernels (int8 GEMV, layout), hours -> bytes.
* F3 selective transformer: skip transformer steps on regions the CMs code nearly free.
* F4 weights-count-once via comp9 deriving the model from its input (online/stat-initialised weights).
* F5 non-weight payload (~300 KB code+dictionary, counted twice): self-compressed decompressor stub.
* F6 article reordering by similarity.
* F7 new reversible markup transforms (tables, entities, numbers/dates, interwiki links).
* F8 tokenizer with fewer tokens per byte (time freed for the transformer).
* F9 a neural sequence class with cheaper per-token CPU cost at larger size.

**Status 2026-11-19T15:25Z.** F1 negative (typed model 1.219 MB vs the leader's block at 1.07–1.12 MB); switched to F7b
(non-census bot families), negative (ceiling < ~60 KB). F2/F3/F4/F5 killed or owned elsewhere (08 kernel, 10 numbers);
see docs/notes/09-metadata-relational.md.
