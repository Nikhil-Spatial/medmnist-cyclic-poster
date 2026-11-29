#!/bin/bash
# Smoke test for the 3D ViT-B/16: checks the 2D path is the unchanged ViT,
# then trains 1 epoch on 128 samples of each of the 6 3D datasets.
#   sbatch medmnistplus/smoke_3d.sbatch
#SBATCH --job-name=vit3d_smoke
#SBATCH --account=grp_jliang12
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/nugra/rethinking-model-prototyping-MedMNISTPlus/logs/slurm/vit3d_smoke_%j.log

source /scratch/nugra/2026Fall-CSE507-Ark-Container/medmnistplus/common.sh
set -euo pipefail
export PYTHONNOUSERSITE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HOME="$HF" HF_HUB_OFFLINE=1

"$PY" -u "$HERE/train3d.py" --smoke --size "$SIZE_3D" --data_path "$DATA"
