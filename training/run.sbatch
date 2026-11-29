#!/bin/bash
# One ViT-B/16 run: one dataset, one seed. Submitted by submit.sh, which sets
# DIM (2d|3d), DATASET and the array of seed indices (0-9, see common.sh).
# Each run writes its own log: logs/<DIM>/<dataset>/<dataset>_seed<seed>_job<id>.log
#SBATCH --account=grp_jliang12
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00

source /scratch/nugra/2026Fall-CSE507-Ark-Container/medmnistplus/common.sh
set -euo pipefail
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
exec > "$LOGS/$DIM/$DATASET/${DATASET}_seed${SEED}_job${SLURM_ARRAY_JOB_ID}.log" 2>&1

export PYTHONNOUSERSITE=1                 # ignore packages in ~/.local
export CUBLAS_WORKSPACE_CONFIG=:4096:8   # required by torch.use_deterministic_algorithms(True)
export HF_HOME="$HF" HF_HUB_OFFLINE=1     # weights cached by setup.sh; no downloads on compute nodes

echo "RUN dataset=$DATASET seed=$SEED dim=$DIM node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
"$PY" -c "import timm; print('weights tag:', timm.create_model('vit_base_patch16_224', pretrained=False).pretrained_cfg['tag'])"

if [[ "$DIM" == 2d ]]; then
    cd "$REPO"
    "$PY" -u main.py --config_file ./config_vit224.yaml \
        --dataset "$DATASET" --img_size "$SIZE_2D" --training_procedure endToEnd \
        --architecture vit_base_patch16_224 --seed "$SEED"
else
    "$PY" -u "$HERE/train3d.py" --dataset "$DATASET" --seed "$SEED" --size "$SIZE_3D" \
        --data_path "$DATA" --output_path "$OUT/3d"
fi
