#!/bin/bash
# One-time setup on a Sol LOGIN node for the MedMNIST v2 ViT-B/16 experiments:
# environment, all 18 datasets (12 2D at 224x224, 6 3D at 28^3), pretrained
# weights, config for the authors' 2D code, log folders. Safe to re-run.
#   bash medmnistplus/setup.sh
set -eo pipefail
source /scratch/nugra/2026Fall-CSE507-Ark-Container/medmnistplus/common.sh
export PYTHONNOUSERSITE=1   # ignore packages in ~/.local

mkdir -p "$DATA" "$OUT" "$HF" "$LOGS/slurm"
for name in "${DATASETS_2D[@]}"; do mkdir -p "$LOGS/2d/$name"; done
for name in "${DATASETS_3D[@]}"; do mkdir -p "$LOGS/3d/$name"; done

# 0. Environment: create it if absent, install whatever packages are missing.
if [[ ! -x "$PY" ]]; then
    echo "Creating environment $ENV ..."
    module load mamba/latest
    mamba create -y -p "$ENV" python=3.11
fi
if ! "$PY" -c "import torch, torchvision" 2>/dev/null; then
    echo "Installing PyTorch (CUDA 12.4) ..."
    "$PY" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
fi
if ! "$PY" -c "import timm, medmnist, sklearn, yaml, tqdm" 2>/dev/null; then
    echo "Installing timm, medmnist, scikit-learn, pyyaml, tqdm ..."
    "$PY" -m pip install "timm>=1.0,<1.1" "medmnist>=3.0" scikit-learn pyyaml tqdm
fi
"$PY" -c "import torch, timm, medmnist; print('env ok: torch', torch.__version__, '| timm', timm.__version__, '| medmnist', medmnist.__version__)"

# 1. Download each dataset unless a verified copy is already there. Files are
# streamed and checksummed, never loaded: loading the big ones takes several
# GB of RAM and login nodes kill that.
echo "Getting datasets (checksums take ~10 s per GB) ..."
args=()
for name in "${DATASETS_2D[@]}"; do args+=("$name:$SIZE_2D"); done
for name in "${DATASETS_3D[@]}"; do args+=("$name:$SIZE_3D"); done
"$PY" - "$DATA" "${args[@]}" <<'EOF'
import os, sys, zipfile
import numpy as np
from medmnist import INFO
from torchvision.datasets.utils import check_integrity, download_url

data = sys.argv[1]
for arg in sys.argv[2:]:
    name, size = arg.split(':')
    size = int(size)
    suffix = '' if size == 28 else f'_{size}'  # medmnist's file naming
    file, md5, url = f'{name}{suffix}.npz', INFO[name][f'MD5{suffix}'], INFO[name][f'url{suffix}']
    path = os.path.join(data, file)
    if os.path.lexists(path) and not check_integrity(path, md5):
        print(f'bad      {file} (incomplete or corrupt), replacing', flush=True)
        os.remove(path)
    if not os.path.lexists(path):
        download_url(url, data, file, md5)  # verifies md5
    # Read only the array headers to confirm the resolution of every split.
    with zipfile.ZipFile(path) as archive:
        sizes = []
        for split in ('train', 'val', 'test'):
            with archive.open(f'{split}_images.npy') as f:
                np.lib.format.read_magic(f)
                shape = np.lib.format.read_array_header_1_0(f)[0]
            expected = (size,) * (3 if name.endswith('3d') else 2)
            assert shape[1:1 + len(expected)] == expected, (file, split, shape)
            sizes.append(shape[0])
    print(f'ok       {file}: train/val/test = {sizes[0]}/{sizes[1]}/{sizes[2]}', flush=True)
EOF

# 2. Cache the pretrained weights so compute nodes need no internet.
echo "Caching ViT-B/16 weights ..."
HF_HOME="$HF" "$PY" -c "import timm; timm.create_model('vit_base_patch16_224', pretrained=True); print('weights cached')"

# 3. Config for the authors' 2D code: the paper's settings with our paths.
sed -e "s|^data_path:.*|data_path: '$DATA'|" \
    -e "s|^output_path:.*|output_path: '$OUT'|" \
    "$REPO/config.yaml" > "$REPO/config_vit224.yaml"
echo "wrote $REPO/config_vit224.yaml"
echo "SETUP DONE"
