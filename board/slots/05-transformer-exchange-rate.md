# Slot 05 — The transformer's exchange rate (bytes per CPU-hour of model)
Claimed: 2026-11-18. Goal: measure what extra transformer capacity buys, via function-preserving growth
(wider MLPs / extra layers initialised to leave the function unchanged) fine-tuned against a matched
control, and the reverse (Fisher-guided unit removal + fine-tune). Output: ΔCE per % of extra inference
cost, comparable with the ~150 KB/CPU-hour of the context-model bank (slot 02).
