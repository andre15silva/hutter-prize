# Slot 44 — ladder screen of four untried ideas (lit review 41: ideas 5, 6, 9, 10)

Claimed 2026-11-24 UTC. Branch `exp/44-ladder-arch` (worktree `$HP_WORK/wt/44`, from `exp/33-scaling-ladder`), code
`harness/slot44/`, runs `$HP_WORK/runs/44-ladder/`. GPU cap 20 GPU-h (account 2026-259, late-binding slots).

## Ideas
5. Selective attention (Leviathan et al. 2410.02703) in the 4 softmax-attention layers, zero-init scale.
6. A separate AttnRes depth mixture for the value stream (MUDDFormer) + value residual (ResFormer).
9. Tie only the KDA projections and gates across layer pairs l <-> l+8 (MLPs and softmax attention unique).
10. AdEMAMix-style slow momentum on Muon and AdamW; Muon weight decay ×4 and ×0.

## Method
Slot 33's calibrated ladder (lr 5e-4 setting): k40/k20/k10 rung parents, fine-tune 60-epoch recovery plan read at e16
against the existing matched control `ftlr0.0005/ctl`; tie: aligned-average damaged restart, 28-epoch plan read at e28
against its own untied control from the same init. Linear fit in ln N, read at N_full, ±2 SE band.

## Status
See board/log.md (slot 44 entries) and docs/notes/44-ladder-arch.md.

## Result (2026-11-24, done)
Killed: selective attention, KDA-only tie, Muon wd ×4. Null: V-stream read + value residual. Harmful as configured:
AdEMAMix α 5. **Live: Muon weight decay 0**, predicted −0.0152 ± 0.0067 bits/token (−0.71 MB at r = 1; step-axis
check −0.31 MB) → proposed full-scale QAT arm. ≈ 15.8 GPU-h. Details: docs/notes/44-ladder-arch.md.
