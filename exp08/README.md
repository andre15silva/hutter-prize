# Slot 08: speculative batching of transformer rows (cost model + drafter traces)

* `specsim.c` drafter accuracy and pass simulation on the package (`zeilen.dump`, `ppmd-probs.float16`); job 18363838.
* `mkrows.c` cuts real fed rows with priors for the timing bench.
* `bench_block.cpp` + `build.sh` time n READ rows as one block with the shipped engine (`TransformerOpt::bench_block`,
  added in `compressor/src/tf1/opt/model_opt.*`) and check bit-identity against single rows; jobs 18363835, 18364059.
* `costsim.c` relative transformer time of speculation policies from the traces and the measured C(m).
Evidence copies: `$HP_WORK/runs/e08/`. Write-up: `docs/notes/08-int-kernel.md` on main.
