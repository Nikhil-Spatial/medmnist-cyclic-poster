#!/bin/bash
# Single-dataset ablation of cyclic training: the exact cyclic.py recipe (augmentation,
# 100 cycles, EMA teacher + consistency loss, best-val-AUC teacher) on ONE dataset at a time.
# Compared with the multi-dataset cyclic run, the only difference is the other datasets, so
# (cyclic - ablation) is the effect of training the datasets together.
# One job per (dataset, seed); seeds = the 3 used for the cyclic runs. Finished runs and
# runs still queued are skipped, so this is safe to re-run.
#   bash medmnistplus/ablation.sh 3d                          # 6 datasets x 3 seeds = 18 jobs
#   bash medmnistplus/ablation.sh 2d                          # 12 datasets x 3 seeds = 36 jobs
#   bash medmnistplus/ablation.sh 2d breastmnist dermamnist   # only these datasets
#   bash medmnistplus/ablation.sh 2d --dry-run                # only show what would be submitted
# 2D runs take ~1 GPU-hour per 15k training images (TissueMNIST ~7 h, BreastMNIST minutes);
# all 36 together are about as much GPU time as the three 2D cyclic runs (~3 x 23 h).
# Logs: $LOGS/cyclic/ablation<dim>_<dataset>_seed<seed>.log
set -eo pipefail
source /scratch/nugra/2026Fall-CSE507-Ark-Container/medmnistplus/common.sh

DIM=$1
shift || true
DRY_RUN=""
SELECTED=()
for arg in "$@"; do
    if [[ "$arg" == --dry-run ]]; then DRY_RUN=1; else SELECTED+=("$arg"); fi
done
case "$DIM" in
    2d) ALL=("${DATASETS_2D[@]}"); TIME=1-00:00:00; MEM=64G ;;
    3d) ALL=("${DATASETS_3D[@]}"); TIME=02:00:00; MEM=32G ;;
    *) echo "usage: bash ablation.sh 2d|3d [--dry-run] [dataset ...]"; exit 2 ;;
esac
if (( ${#SELECTED[@]} )); then
    for dataset in "${SELECTED[@]}"; do
        [[ " ${ALL[*]} " == *" $dataset "* ]] || { echo "unknown $DIM dataset: $dataset"; exit 2; }
    done
    DATASETS=("${SELECTED[@]}")
else
    DATASETS=("${ALL[@]}")
fi
CYCLIC_SEEDS=("${SEEDS[@]:0:3}")  # 9930641 115149041 252139603, as the cyclic runs

for dataset in "${DATASETS[@]}"; do
    for seed in "${CYCLIC_SEEDS[@]}"; do
        exp="ablation${DIM}_${dataset}"
        name="abl${DIM}_${dataset/mnist/}_${seed}"
        if grep -qs "CYCLIC DONE" "$LOGS/cyclic/${exp}_seed${seed}.log"; then
            echo "$exp seed $seed: done"; continue
        fi
        if squeue -h -u "$USER" -n "$name" | grep -q .; then
            echo "$exp seed $seed: queued/running"; continue
        fi
        if [[ -n "$DRY_RUN" ]]; then
            echo "$exp seed $seed: would submit ($TIME, $MEM)"; continue
        fi
        sbatch --job-name="$name" --time="$TIME" --mem="$MEM" \
            --output="$LOGS/slurm/%x_%j.out" \
            --export=ALL,DIM="$DIM",DATASETS="$dataset",EXP="$exp",SEED="$seed" \
            "$HERE/cyclic.sbatch" | sed "s/^/$exp seed $seed: /"
    done
done
