#!/bin/bash
# Ark-style cyclic training of ViT-B/16 on MedMNIST v2, 100 cycles. DIM picks the datasets:
# 2d = the 12 2D sets (224x224, default), 3d = the 6 3D sets (28^3), 2d3d = all 18.
# Resumes from the last finished cycle: if the job times out, submit the same command again.
#   sbatch medmnistplus/cyclic.sbatch                                   # 2D, seed 9930641
#   sbatch --export=ALL,SEED=42 medmnistplus/cyclic.sbatch              # 2D, another seed
#   sbatch --export=ALL,DIM=3d,SEED=42 --time=12:00:00 medmnistplus/cyclic.sbatch    # 3D
#   sbatch --export=ALL,SMOKE=1 --time=02:00:00 medmnistplus/cyclic.sbatch  # 2 tiny cycles on real data
#   sbatch --export=ALL,SMOKE=1,DIM=3d --time=00:30:00 medmnistplus/cyclic.sbatch
# DATASETS (names joined by '+') trains only those datasets with the same recipe, e.g. the
# single-dataset ablation (see ablation.sh):
#   sbatch --export=ALL,DIM=3d,DATASETS=vesselmnist3d,EXP=ablation3d_vesselmnist3d medmnistplus/cyclic.sbatch
# PASS_EVAL=1 also evaluates on every val set after each dataset pass (pass_history.csv, for
# focused / unfocused curves); 2D runs take ~2x as long. Its exp defaults to cyclic<dim>_pass
# so it never resumes from (or overwrites) the run without it:
#   sbatch --export=ALL,DIM=3d,PASS_EVAL=1 --time=06:00:00 medmnistplus/cyclic.sbatch
#   sbatch --export=ALL,SMOKE=1,DIM=2d3d,PASS_EVAL=1 --time=02:00:00 medmnistplus/cyclic.sbatch
# Log: $LOGS/cyclic/<exp>_seed<seed>.log   Outputs: $OUT/cyclic/<exp>_seed<seed>/   (exp default cyclic<dim>)
#SBATCH --job-name=vit_cyclic
#SBATCH --account=grp_jliang12
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=3-00:00:00
#SBATCH --output=/scratch/nugra/rethinking-model-prototyping-MedMNISTPlus/logs/slurm/vit_cyclic_%j.out

source /scratch/nugra/2026Fall-CSE507-Ark-Container/medmnistplus/common.sh
set -euo pipefail
export PYTHONNOUSERSITE=1 HF_HOME="$HF" HF_HUB_OFFLINE=1
SEED=${SEED:-${SEEDS[0]}}
DIM=${DIM:-2d}
PASS=() SUFFIX=''
if [[ "${PASS_EVAL:-0}" == 1 ]]; then PASS=(--eval_every_pass); SUFFIX=_pass; fi
EXP=${EXP:-cyclic$DIM$SUFFIX}
mkdir -p "$LOGS/cyclic"
SIZES=(--size "$SIZE_2D" --size3d "$SIZE_3D")
SUBSET=()
[[ -n "${DATASETS:-}" ]] && SUBSET=(--datasets ${DATASETS//+/ })

if [[ "${SMOKE:-0}" == 1 ]]; then
    exec > "$LOGS/cyclic/smoke_${DIM}${DATASETS:+_${DATASETS//+/_}}${PASS[@]+_pass}_job${SLURM_JOB_ID}.log" 2>&1
    exec "$PY" -u "$HERE/cyclic.py" --smoke --dim "$DIM" ${SUBSET[@]+"${SUBSET[@]}"} ${PASS[@]+"${PASS[@]}"} \
        "${SIZES[@]}" --data_path "$DATA" --output_path "$OUT/cyclic_smoke" --workers 8
fi

exec >> "$LOGS/cyclic/${EXP}_seed${SEED}.log" 2>&1  # appended to on resume
echo "JOB $SLURM_JOB_ID node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) start=$(date)"
exec "$PY" -u "$HERE/cyclic.py" --dim "$DIM" ${SUBSET[@]+"${SUBSET[@]}"} ${PASS[@]+"${PASS[@]}"} --exp "$EXP" \
    --seed "$SEED" "${SIZES[@]}" --data_path "$DATA" --output_path "$OUT/cyclic" --workers 8
