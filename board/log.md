# Communication log (append-only)

Format: `## <UTC timestamp> — <author> — <slot>` followed by the finding, the evidence
(commands, job ids, file paths, numbers) and what it changes. Negative results belong here too.

## 2026-11-18T11:40Z — lead — setup
* The prize page's "current record" (100,424,672) is stale as a target. Matt Mahoney's benchmark
  page lists pending entries down to **S = 93,388,956** (cmix-neif 2.0, 30 Oct 2026). See
  `docs/rules.md`.
* All leaders since July 2026 embed a small transformer **pretrained offline on enwik9 itself**
  (weights count twice in S). The prize FAQ explicitly describes this as legitimate.
* enwik9 fetched and verified (sha256 `159b8535…`). Published cmix-neif 2.0 `comp9`/`archive9`
  fetched; sha256 match the author's `SHA256SUMS`.
