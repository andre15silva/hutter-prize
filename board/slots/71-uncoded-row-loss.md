# Slot 71 (fresh explorer): rows the coder never pays for, inside the training loss

**Family.** Question one design choice of the transformer's training: *the loss covers every row the network
reads*. Some rows are inserted context (link context and other inserted classes, ~2.5 h of the 26.5 h of
inference for link context alone, so roughly 10-20 % of rows) and are never coded. If the trainer puts
cross-entropy on them, a share of the network's fixed capacity (bytes are the binding resource, not hours) goes to
rows worth 0 B of S. Masking them (or, more generally, weighting each row by what the coder pays for it) moves that
capacity to coded rows.

**Ceiling (arithmetic).** If a share f ≈ 0.10-0.20 of the loss mass sits on uncoded rows, masking is roughly a
1/(1-f) ≈ 1.1-1.25× increase of the capacity spent on coded rows. Using the project's exchange rate
(0.01 bits/token = 0.47 MB), a 0.005-0.012 bits/token gain on coded rows would be 0.23-0.55 MB, with zero
extra bytes and zero extra run time. Plausible ceiling ≈ 0.3-0.5 MB; it is 0 if they are already masked.

**What I will deliberately not assume.** (1) That the main line's trainer already masks uncoded rows: I will read
it. (2) That predicting inserted rows is harmless "practice" for the coded rows (it may be, which is the main way
this dies). (3) That a gain in in-sample bits/token on coded rows passes to S at the usual 0.77 without a check.
(4) That the ladder's ln-N extrapolation holds for a loss-mask change (I will look at the trend over rungs).

**Falsifying experiment (cheap first).**
1. Read the trainer and the row builder (free). Kill line: uncoded rows already carry zero loss weight, or they
   are < 5 % of the loss mass -> dead (ceiling < 0.1 MB).
2. If alive: ladder fine-tune from the trained parent at one or two rungs, masked vs unmasked control (same
   steps, same seed), compare strict bits/token on coded rows only. Kill line (to be written in board/log.md before
   running): gain < 0.002 bits/token at the rung -> dead. Budget ≤ 5 GPU-h.

**Untried-families list (my own, written before reading the claims).**
* Non-weight bytes of the programs (~298 KB per copy, counted twice): what is inside the binary beyond what slot 11's
  flags/packer covered. Ceiling 0-0.3 MB; kill = inspect the binary (minutes).
* Dictionary growth for the transformer (opposite direction of slot 55). Taken meanwhile by slot 70.
* Retrained longer softmax reach (4096) bought with spare hours; questions slot 61's by-reading estimate. ≤ 0.3-0.47 MB
  minus attention time; 3-5 GPU-h.
* Shape at fixed bytes: depth/width ratio and the KDA:softmax layer mix. Paper check from slots 28/38 suggests the
  aspect ratio is near its optimum (< 0.1 MB); layer mix unknown (0.1-0.3 MB).
* Zero-byte online second neural model mixed in, run in freed hours (0.1-0.2 MB).
* The judge's time allowance on an AVX-heavy workload (validity, not gain). Taken meanwhile by slot 70.
* Encoder-side choice among equivalent parses with a deterministic decoder (≈ 0 on paper).
