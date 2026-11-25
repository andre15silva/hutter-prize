# Slot 01 (L0 verifier): shared settings of the transformer trainer scripts. Source this; do not execute.
#
# Layout (all outside git, made by harness/gpu/assemble_tree.sh from the read-only upstream clone):
#   $HP_TRAIN/tree      TFT_TREE: upstream tf/tree_upstream + tf/tree_overlay + patch_paket11.py
#   $HP_TRAIN/3_train   copy of upstream tf/3_train (tree/ = rx3a.py, rx7q.py, rx7r.py ...; chain/; export/)
#   $HP_TRAIN/2_package copy of upstream tf/2_package (patcher, package checks)
_HP_GPU_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$_HP_GPU_DIR/../env.sh"
export HP_GPU_DIR="$_HP_GPU_DIR"
export HP_TRAIN="${HP_TRAIN:-$HP_WORK/train}"
export TFT_TREE="$HP_TRAIN/tree"
export HP_T3="$HP_TRAIN/3_train"
export HP_PY="${HP_PY:-$HP_WORK/venvs/train-env/.venv/bin/python}"
# the shipped container of cmix-neif 2.0 (baseline of every proxy), its size and the published strict evaluation
export HP_BASE_CONTAINER="$HP_WORK/upstream/cmix-neif-2.0/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"
export HP_BASE_CONTAINER_SHA256=729694cba4969b7d833686ed3f597ff04d3b226da849d5f8004ec020a0ed9563
export HP_BASE_CONTAINER_BYTES=3744629
export HP_BASE_BITS=1.4050690846150837      # training/tf/3_train/chain/results/fp32.json (in-sample, strict, window 2048)
export HP_BASE_NSCORED=487298491
export HP_FULL_NTOKENS=488038367

# hp_train_env <package dir>: the environment of upstream's training hosts (reproduce.sh of cmix-neif 2.0,
# verbatim) for a flat package directory (package files + ppmd-probs.float16 in one directory).
hp_train_env() {
  export PKG="$1"
  export TFT_GEOMETRY=poc8m_w2048 PK_DUMP_DIR="$PKG" TFT_DATA_DIR="$PKG" TFT_MMAP=1 ZCTX_ARM=pkd ZCTX_SEED=20260901 \
    PK_LAST_X0ROW=1 PK_REDIRMERGE=1 PK_SLOT_DIM=16 TFT_OPTIMIZER_BATCH_TOKENS=1048576 \
    TFT_MICRO_BATCH_TOKENS="${TFT_MICRO_BATCH_TOKENS:-131072}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
    NCCL_P2P_DISABLE=1 NCCL_CUMEM_ENABLE=0 NCCL_NVLS_ENABLE=0 TORCH_NCCL_ASYNC_ERROR_HANDLING=0 \
    RANK_CHECK_STEPS=20,1000
  # ours (no effect on numerics): keep caches and bytecode off the home and project file systems
  export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
  local c="${HP_CACHE_DIR:-}"
  if [ -z "$c" ]; then
    c="/tmp/hp-cache-${USER:-u}-${SLURM_JOB_ID:-$$}"
    [ -d /scratch/local ] && [ -w /scratch/local ] && c="/scratch/local/hp-cache-${USER:-u}-${SLURM_JOB_ID:-$$}"
  fi
  mkdir -p "$c/triton" "$c/inductor"
  export TRITON_CACHE_DIR="$c/triton" TORCHINDUCTOR_CACHE_DIR="$c/inductor"
  # triton and torch.compile need a C compiler at run time: the system gcc rather than a wrapper from a module path
  if [ -z "${CC:-}" ] && [ -z "${HP_IN_CONTAINER:-}" ] && [ -x /usr/bin/gcc ]; then export CC=/usr/bin/gcc; fi
}

# hp_port: a master port for torch.distributed.run that two jobs on one node do not share
hp_port() { echo $(( 20000 + ${SLURM_JOB_ID:-$$} % 20000 )); }

# hp_trun <ranks> <script in 3_train/tree> <cfg.json>: one distributed run, as upstream's reproduce.sh `run`
hp_trun() {
  local n=$1 sc=$2 c=$3
  ( cd "$HP_T3/tree" && "$HP_PY" -m torch.distributed.run --nproc_per_node "$n" --master_port "$(hp_port)" "$sc" "$c" )
}
