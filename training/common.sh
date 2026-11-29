# Shared settings for the MedMNIST v2 ViT-B/16 experiments.
# Sourced by setup.sh, submit.sh and run.sbatch; not run directly.

ENV=/scratch/nugra/envs/medmnistplus
PY="$ENV/bin/python"
HERE=/scratch/nugra/2026Fall-CSE507-Ark-Container/medmnistplus   # these scripts
REPO=/scratch/nugra/rethinking-model-prototyping-MedMNISTPlus      # authors' 2D code
DATA=/scratch/nugra/medmnistplus_data                              # <name>_224.npz (2D), <name>.npz (3D)
OUT=/scratch/nugra/medmnistplus_runs                               # checkpoints
LOGS="$REPO/logs"                                                  # 2d/<dataset>/, 3d/<dataset>/, slurm/
HF=/scratch/nugra/hf_cache                                         # pretrained ViT weights

DATASETS_2D=(bloodmnist breastmnist chestmnist dermamnist octmnist organamnist
             organcmnist organsmnist pathmnist pneumoniamnist retinamnist tissuemnist)
DATASETS_3D=(organmnist3d nodulemnist3d adrenalmnist3d fracturemnist3d vesselmnist3d synapsemnist3d)
SIZE_2D=224   # MedMNIST+ resolution used for the paper baselines
SIZE_3D=28    # official MedMNIST v2 3D resolution

# 10 seeds per dataset: the paper's 3 first (already run for 4 datasets), then 7 more.
SEEDS=(9930641 115149041 252139603 42 123 2024 3407 31415 65537 8675309)
