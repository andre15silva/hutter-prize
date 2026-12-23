# Slot 107: per-row activation min-scale in the compressor's engine (J038-A)

Branch `exp/107-engine-minscale` (from `exp/97-crumbs-bank@c3110c5`, the slot 80 candidate + slot 97's guarded
patches). Slot file `board/slots/107-engine-minscale.md` has the pre-registration and the log. Code:
`compressor/src/tf1/opt/minscale107.h` and the `#if HP107_MINSCALE` blocks in `model_opt.cpp`, `qmat_dense.{h,cpp}`,
`qmat_sparse.{h,cpp}`, `arena_build.{h,cpp}` and `attn.cpp`. Harness: `harness/slot107/`. Runs: `$HP_RUNS/107-minscale/`.

## What min-scale is
Each static int8 activation scale s becomes s_t = min(s, max|x_t| / 127) for row t (one token vector). The output
of the matvec that reads those codes is multiplied by ρ_t = s_t / s. A row with small values gets finer codes. A row
that already fills the int8 range keeps s. Encoder and decoder compute the same floats, so the stream decodes
exactly. The container does not change.

## Variants (`-DHP107_MINSCALE=k`)
k = 0 is the default; it gives the same L1 image as slot 88's `88-l1-cand`, byte for byte.

| k | what changes | engine Δ bits/token (96 docs) | L1 article instr. | Δh | ΔS (L1) |
|---|---|---:|---:|---:|---:|
| 1 | mlp.down input (relu² codes) + attention out-proj input | −0.001039 ± 0.000244 | +1.120 % | +0.563 h | −49.0 KB |
| 2 | 1 + softmax V | −0.001068 ± 0.000243 | not run | | |
| 3 | every matvec input except keys | −0.001115 ± 0.000262 | +2.382 % | +1.198 h | −52.4 KB |
| 4 | 1, but relu² codes keep the static zero set | −0.000819 ± 0.000233 | +1.137 % | +0.571 h | −48.8 KB |
| 5 | 4 in fused kernels (same codes as 4) | = 4 | +0.320 % | +0.161 h | = 4 (−48.2 KB with its program size) |
| **6** | 5 with relu and the zero test as one mask | = 4 | **+0.231 %** | **+0.117 h** | = 4 (**−48.0 KB** with its program size) |

Slot 99 container, MS1 vs its own control (same node): ΔS −40.4 KB, article instructions +1.118 %, cycles +2.82 %.

How ΔS is computed: ΔS = Δpre + Δart × F_bytes + 2 × Δcomp9 at P = 30,064,200 (F_bytes 48.98, central (a)).
How Δh is computed: Δh = ΔI_pre/I_pre × 1.07 h + ΔI_art/I_art × 49.49 h, with κ = 1. The control is slot 88's B1 run
(exact bytes and instructions).

## What we learned
1. **The engine gets the reference gain.** On the same 96 documents, MS1 gives −0.00104 bits/token in the engine and
   −0.00097 in slot 106's PyTorch evaluator. On the L1 coder it is −49 KB on b80w_fin and −40 KB on the slot 99 model.
   That matches slot 106's −47 KB estimate.
2. **Nearly all of the gain is in the mlp.down codes.** In PyTorch, mlp.down alone gives −0.00069 and out-proj alone
   +0.00005 ± 0.00025. Softmax V and the other sites add nothing measurable.
3. **Keeping the static zero set costs nothing in bytes.** MS4 makes a relu² code that is 0 at s stay 0. On the coder
   it equals MS1: −48.8 vs −49.0 KB. The gain comes from the finer codes of the non-zero entries, not from new
   non-zeros. The engine check put MS4 0.0002 bits/token behind MS1, but that is inside the noise (± 0.00015).
4. **Run-time cost is the whole question.** A plain implementation (extra passes over the 1,024-wide relu² vector,
   matvec into scratch, then a scaled add) costs +1.1 % of instructions, about 0.57 h. That is 4× over the line.
   Fusing removes most of it, because the cost is passes over memory, not arithmetic:
   - the row max goes into the mlp.up epilogue;
   - the codes and the zero test take one pass;
   - the ratio becomes an fma in the down-projection and out-projection epilogues.
   MS6 then merges relu and the zero test into one mask, with a per-layer threshold computed when the arenas are
   built. That leaves about one extra vector op per 8 outputs, plus the epilogue max.
5. **Row-fixture instructions predict L1 instructions.** `row_ce` + `perf stat` on the 96 documents gives one fixed
   factor for both variants measured: L1 article Δ = 0.67–0.68 × fixture Δ (MS4 1.674 % → 1.137 %, MS5 0.478 % →
   0.320 %). A new engine variant can be priced in 2 core-minutes before spending an L1 run.

## Reproduce
* Engine vs PyTorch: `sbatch --export=ALL,OUTR=…,MSLIST="0 1 4",ARMS=…,TOKENS=200000 harness/slot107/check107.sbatch`
  then `compare107.py OUTR "4:1,1:2"`. `PERF=1` adds `perf stat` instruction counts, and `SKIP_TORCH=1` with a copied
  `fx.bin` reuses a fixture.
* L1: build with `harness/slurm/ltbuild.sbatch` (DEFS += `-DHP107_MINSCALE=k`), run with `harness/slot107/par107.sbatch`,
  analyse with `harness/slot107/analyze107.py RUNS_DIR --at P`.
* Prefix decode: `harness/slot107/dec107.sbatch` (BUILD, RES, DSTOP).

## Verdict
**MS6 passes the pre-registered bank line:**
* ΔS −48.0 KB, band −60.6 to −31.4. This is MS4's bytes at 30,064,200 with MS6's program, +2 × 1,176 B.
* Δh +0.117 h at κ = 1, under the 0.15 h line. This is MS6's own L1 run to 22,047,080, 3 MB of articles, with
  per-MB article instruction deltas of +0.22, +0.23 and +0.25 %.
* MS6's output bytes equal MS4's and MS5's at every one of the 441 common ticks.
* The prefix decode of the MS5 stream to 10,021,400 is EXACT. MS5's codes are bit-identical to MS6's.

At slot 105's hour price (69–85 KB/h) the net is about −38 to −40 KB.

MS1 and MS3 fail on time and are killed: +0.56 h and +1.20 h. MS4 and MS5 are superseded by MS6.

Caveat: MS4–MS6 were designed after the MS1 interim, but each was pre-registered before its own L1 run. Cycles were
not measured on the same node for MS6. For MS1, the same-node cycles rose 2.5× faster than instructions, partly from
the extra relu² non-zeros that MS6 does not have. The full verification run's wall time is the real check.

## Next
* Bundle `-DHP107_MINSCALE=6` into the next full verification run. It adds 0 B to the container and 1,176 B to the
  L1 image.
* Check whether MS6 is additive with slot 108 and the other engine items. It changes only the mlp.down and out-proj
  input codes.
* On the slot 99 model, expect about −40 KB (its MS1 pair) at the same time cost.
* Cheaper still:
  - fold the out-proj absmax into the producer of `gn`;
  - drop the out-proj part entirely (PyTorch: +0.00005 ± 0.00025 alone);
  - price each change with the row-fixture `perf stat` (factor 0.67) before any L1 run.
* Harness note: `-c 1` on berzelius-cpu gives a whole core (both hyperthreads) and bills 1. The single-arm runs
  here used `-c 2` and wasted one billed core each.
