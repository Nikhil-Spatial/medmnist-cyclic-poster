#!/bin/bash
# Submit every (dataset, seed) run that hasn't finished yet: one job array per
# dataset, 10 seeds each (common.sh), at most 4 running per dataset.
# Runs with a finished log are skipped, so this is safe to re-run after failures.
#   bash medmnistplus/submit.sh 2d            # or 3d
#   bash medmnistplus/submit.sh 2d --dry-run  # only show what would be submitted
set -eo pipefail
source /scratch/nugra/2026Fall-CSE507-Ark-Container/medmnistplus/common.sh

DIM=$1
DRY_RUN=$2
case "$DIM" in
    2d) DATASETS=("${DATASETS_2D[@]}") ;;
    3d) DATASETS=("${DATASETS_3D[@]}") ;;
    *) echo "usage: bash submit.sh 2d|3d [--dry-run]"; exit 2 ;;
esac
mkdir -p "$LOGS/slurm"

# Move logs from the first reproduction (logs/vit224_<job>_<task>.log) into the
# per-dataset layout so their seeds count as done.
for f in "$LOGS"/vit224_*.log; do
    [[ -e "$f" ]] || continue
    dataset="" seed=""
    read -r dataset seed < <(sed -nE '1s/^RUN dataset=(\S+) seed=([0-9]+).*/\1 \2/p' "$f") || true
    [[ -n "$dataset" ]] || continue
    job=$(basename "$f" | cut -d_ -f2)
    mkdir -p "$LOGS/2d/$dataset"
    mv "$f" "$LOGS/2d/$dataset/${dataset}_seed${seed}_job${job}.log"
    echo "moved $(basename "$f") -> 2d/$dataset/"
done

for dataset in "${DATASETS[@]}"; do
    mkdir -p "$LOGS/$DIM/$dataset"
    name="vit${DIM}_${dataset}"
    if squeue -h -u "$USER" -n "$name" | grep -q .; then
        echo "$dataset: jobs still queued/running, skipped"; continue
    fi
    todo=()
    for i in "${!SEEDS[@]}"; do
        if ! grep -qs "Finished current run" "$LOGS/$DIM/$dataset/${dataset}_seed${SEEDS[$i]}_"*.log; then
            todo+=("$i")
        fi
    done
    if (( ${#todo[@]} == 0 )); then echo "$dataset: all ${#SEEDS[@]} seeds done"; continue; fi
    array=$(IFS=,; echo "${todo[*]}")
    if [[ "$DRY_RUN" == --dry-run ]]; then
        echo "$dataset: would submit ${#todo[@]} runs (seed indices $array)"; continue
    fi
    sbatch --job-name="$name" --array="$array%4" --output="$LOGS/slurm/%x_%A_%a.out" \
        --export=ALL,DIM="$DIM",DATASET="$dataset" "$HERE/run.sbatch" | sed "s/^/$dataset: /"
done
