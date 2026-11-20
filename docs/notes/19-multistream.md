# Slot 19 (fresh explorer): multi-stream decoding

Branch `exp/19-multistream` (worktree `$HP_WORK/wt/19`, based on `exp/09-l1dump`; scripts in `harness/explore19/`).
Evidence: `$HP_WORK/runs/e19/`, `$HP_WORK/runs/19-ilv4/`, `$HP_WORK/runs/19-ilv8/`. Jobs 18379149/18379153 (orders),
18379154 (B=4), 18379155 (B=8), 18386298 (comparison), 18379158/166/172 (script tests). About 22 core-hours in all.

## What
The idea breaks one assumption: that the decoder processes a single token stream. Cut the coder stream into B
independent streams and decode them in lockstep. Each transformer call is then a block of B rows, so the int8
weights stream from L3 once per B tokens. No rows are speculated, unlike slot 08. The CPU models keep their big
tables shared and get per-stream small state, so the table reads of B streams can overlap. The result is not
bit-exact with the leader, and it is not meant to be.

What I chose not to assume: that the decoder must be bit-exact with the leader; that the CPU models need a single
history; that 08's speculation ceiling applies to independent streams.

## Gross bound (from peers' measurements, no new compute)
* Transformer: slot 08's per-row block cost C(n)/n is exactly what a B-stream decoder pays per row. On Zen 4 it is
  0.783–0.790 for B=4 and 0.768–0.777 for B=8; on Zen 2 it is 0.825 and 0.818. Attention and KDA are per-row work
  and do not shrink. Over ~24 h of read rows this frees 4.2–5.6 h.
* CPU models: slot 15 bounds all memory stalls in the context maps and the FW head at 6–7 h. Across streams,
  plausibly 0–2 h of that can be hidden.
* Total: 4.2–7.5 h, worth **0.36–1.1 MB of S** at 85–150 KB/h, before the split cost. The target machine is Zen 3,
  where the gain is probably nearer the Zen 2 end.

## The falsifier: what the split costs (L1, exact)
**Proxy.** I took the first 6,400 ordered units of the leader's order (index 71,148 on, 30.6 MB of stream, all
inside the 10 % prefix). I cut them into B chunks of equal raw bytes and re-emitted them in byte lockstep at page
granularity (`interleave_order.py`): the next unit always comes from the chunk that has emitted the fewest bytes.
Each page keeps its in-chunk neighbours but now sits ~B−1 foreign pages away from them. Early pages of late chunks
are coded early. This is the history that a lockstep B-stream decoder would see.

**Runs.** Build `09-ord` (`L1_ORDER_IN`), run to 10 % and compared with slot 09's control dump 18364229
(`region_cost.py`). The metadata block is written in stream order, so all later offsets shift. Pages are therefore
matched by sequence and content hash. The region is the span of pages whose order differs. The pages before and
after it agree to within ±160 B.

| region (30.6 MB stream, control final 5,034,024 B) | B=4 (18379154) | B=8 (18379155) |
|---|---:|---:|
| final | **+34,782 B (+0.691 %)** | **+43,661 B (+0.867 %)** |
| transformer alone | +0.486 % | +0.562 % |
| fxcm | +1.250 % | +1.662 % |
| PPMd | +0.276 % | +0.337 % |
| matched pages only (final, ± 1 s.e.) | +24,172 ± 2,835 B | +29,246 ± 2,627 B |

The region in the variant is 5.8 KB (B=4) and 8.4 KB (B=8) of stream bytes longer. Some page bytes depend on what
was coded before them (the edit-comment index and the derivable link-text marks). That length change is a real
part of the split cost, and the "matched pages" row leaves it out. Outside the region, the metadata block costs a
further ~5 KB more; that is an artefact of the proxy and is excluded.

**Reading.** The fxcm context models lose most (+1.3 to +1.7 %). They depend on recency and locality, and
interleaving dilutes both. The transformer's +0.5 % is mostly the train/test shift that every reordering shows (slot
09: +0.3 to +0.5 % for the TF-IDF orders). A transformer retrained on a multi-stream package could recover part of
that.

## What it is worth
Extrapolated to all article text (76.4 MB of payload), the split costs **−530 KB (B=4) / −660 KB (B=8) of S**, or
−370 / −440 KB on matched pages only. Against the gross 0.36–1.1 MB:
* the net is about −0.2 to +0.5 MB with optimistic latency hiding and a retrained transformer;
* the central estimate is roughly 0.

Shipping it would take weeks of engineering in a 50-hour program: per-stream text areas in the 14 GB paged PPMd,
per-stream state in every model, and probably per-stream mixers. **Verdict: dead at the kill line (> +0.5 %).** It is
recorded on the chart as the split cost alone (−530 / −660 KB), following the convention that freed time is not
credited.

Confidence: moderate. The proxy has chunks of 6–8 MB rather than ~60–120 MB, and it interleaves at page rather than
byte granularity. Byte interleaving with shared mixers would cost more, and per-stream mixers would cost about the
same. Longer chunks change the history asymmetry, but not the locality loss that dominates here.

## What I would try next
* Not this family. A split that loses less is unlikely: the loss is the CPU models' locality, which is the same
  thing the leader's article order is worth (slot 09: ~1.4 % vs random).
* If someone wants to revisit it, the cheapest further check is B=2. C(2)/n is 0.835–0.841, so it frees ~3.9 h
  (0.33–0.58 MB). Its split cost would have to stay under ~0.3 %, about half of the B=4 cost. I judge that unlikely.
