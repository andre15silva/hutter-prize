# How work is organised: the discovery protocol

This project applies the findings of *Scaling Discovery through Test-Time Communication*
(Park et al., arXiv 2609.21032): several identical peer agents working the same problem in
parallel beat the best of the same number of independent agents **when (a) there is a clear,
dense, trustworthy measure of progress and (b) every agent has a full budget of its own**; with
weak feedback or thin budgets, communication is a tax and agents herd. The protocol below is
built to satisfy (a) and (b) and to resist herding.

## 1. The verifier comes first
No claim counts without a measurement from the shared harness (`harness/`). Evidence levels:

| level | what is measured | cost | what it may be used for |
|---|---|---|---|
| L0 | offline model metric (e.g. transformer bits/row on the training package) + exact bytes of anything embedded | minutes, GPU | steering training/architecture work |
| L1 | coder run on a fixed prefix/sample of the coder stream, same binary otherwise | hours, 1 core | steering coder/mixer/preprocessing work |
| L2 | full `comp9` run on enwik9: exact `S` | ~2 days, 1 core | candidate results |
| L3 | L2 + full decompression, bit-exact round trip, time and memory inside the limits | ~4 days, 1 core | **the only level reported as a result on `main`** |

Every proxy (L0/L1) must state its measured relationship to L2 before it is used to make
decisions; that calibration is recorded in `docs/proxies.md`.

## 2. Shared state (all in git)
* `board/scoreboard.tsv` — one row per measured result: id, date, branch@commit, level, S or proxy
  value, time, memory, parent result, one-line description, path to evidence.
* `board/log.md` — append-only communication log: timestamped findings with reproducible evidence,
  including **negative results and disconfirming evidence**. Never edited, only appended.
* `board/slots/NN-name.md` — a claimed line of attack. Claiming = creating the file (first commit
  wins). Before claiming, read the existing slots and cover a *different* part of the search space.

## 3. Rules for agents
1. Do not agree early: each agent keeps its own approach until another approach clearly beats it
   on a **measured, reproduced** result.
2. Adopt a peer's finding only with a recorded reason (measured improvement, replication, or an
   actionable alternative to a blocked approach) — and keep one meaningful variation alive.
3. Plateau rule: three consecutive attempts with no strict improvement ⇒ switch to a structurally
   different family and log why.
4. Never end a work session with only a plan; leave a measurement or a logged negative result.
5. Keep the measurement honest: full-length runs are pinned to one core, on node-local disk,
   memory counted over the whole process tree; a result that fails the round trip is not a result.

## 4. Branches
* `main` — the human-facing page: README with current results, what was tried, what is next.
* `baseline/<name>` — unmodified upstream trees we build on (with their licences).
* `exp/<slot>-<topic>` — experiment branches; merged to `main` only as documentation/results,
  code lands on the current best line `best`.
