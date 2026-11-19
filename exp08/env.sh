# Shared configuration for all harness scripts. Source this; do not execute.
# Everything large (datasets, upstream clones, containers, run outputs) lives in
# HP_WORK, outside git. The repo only holds code, docs, and result records.
export HP_REPO="${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}"
export HP_WORK="${HP_WORK:-/proj/assert-berzelius/users/x_andaf/hutter-prize-work}"
export HP_ENWIK9="$HP_WORK/data/enwik9"
export HP_ENWIK9_SHA256="159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc"
export HP_SIF="$HP_WORK/containers/hp-build.sif"
export HP_RUNS="$HP_WORK/runs"
# Slurm account charged for jobs (2026-259 has far better queue priority than 2026-167 as of 2026-11-18).
export HP_ACCOUNT="${HP_ACCOUNT:-berzelius-2026-259}"
