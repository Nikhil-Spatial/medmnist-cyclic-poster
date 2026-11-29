# One ViT, Eighteen Datasets: Where Does the Gain of Cyclic Training Come From?

**CSE 507 course project, Arizona State University**

We train one ViT-B/16 on the MedMNIST v2 benchmark with Ark-style cyclic training: 12 2D datasets, 6 3D datasets, and all 18 together. A single-dataset ablation then separates the effect of the **training recipe** from **cross-dataset synergy**.

**Finding:** the gain of cyclic training comes from the recipe (augmentation, long training, an EMA teacher with a consistency loss), not from the datasets helping each other. Training each dataset alone with that recipe beats every multi-dataset setup, in both 2D and 3D.

## Poster

[`poster.pptx`](poster.pptx) is 36 × 24 in. **Print it at 200% for a 72 × 48 in poster.** Every shape is named in PowerPoint's Selection Pane, for example `Result 1 table`.

## Results

Test AUC (%), mean over datasets. Cyclic and ablation runs are evaluated with the best-validation teacher.

| Mean AUC | Published | Independent | **Ablation** | Cyclic (same dim.) | Cyclic 2D+3D |
|---|---|---|---|---|---|
| 2D (12 datasets) | 94.08 (ViT-B/16) | 93.90 | **96.48** | 94.41 | 94.25 |
| 3D (6 datasets) | 86.33 (ResNet-50+3D) | 78.52 | **84.26** | 83.03 | 82.42 |

Each step from the ablation to the joint models, as a change in mean test AUC (paired t-test by seed, n = 3):

| Step | 2D | 3D |
|---|---|---|
| Independent → ablation (the recipe) | +2.66 (p < 0.001) | +5.53 (p = 0.026) |
| Ablation → cyclic, same dimension (adding datasets) | −2.07 (p = 0.001) | −1.23 (p = 0.29) |
| Cyclic → cyclic 2D+3D (adding the other dimension) | −0.16 (p = 0.12) | −0.61 (p = 0.68) |

The published references are Doerrich et al. 2025 (MedMNIST+) for the 2D ViT-B/16 and Yang et al. 2023 (MedMNIST v2) for the 3D ResNet-50+3D.

## Experimental setups

| Setup | Datasets per model | Recipe | Seeds |
|---|---|---|---|
| Independent 2D | 1 | MedMNIST+ recipe: AdamW 1e-4, cosine schedule, early stopping (patience 5), no augmentation | 10 |
| Independent 3D | 1 | Same recipe. ViT-B/16 with a Conv3d 4³ cube embedding (343 tokens) | 10 |
| Ablation | 1 | Cyclic recipe on one dataset | 3 |
| Cyclic 2D / 3D / 2D+3D | 12 / 6 / 18 | Cyclic recipe, one head per dataset, one pass per dataset per cycle | 3 |

The cyclic recipe:
- **Schedule:** 100 cycles. Learning rate 1e-4 → 1e-6 with 5 warmup cycles and a cosine decay, AdamW (weight decay 0.01), batch size 64, bf16.
- **Teacher:** an EMA teacher whose momentum rises from 0.9 to 1. The student's loss mixes cross-entropy with a teacher–student consistency loss.
- **Augmentation:** random resized crop, rotation of ±10°, and intensity jitter.

Shared details:
- **Initialization:** every model starts from timm `vit_base_patch16_224` (`augreg2_in21k_ft_in1k`).
- **Data and metrics:** official MedMNIST train/val/test splits. ACC and AUC come from `medmnist.evaluator`.
- **Checkpoint selection:** independent runs use the epoch with the lowest validation loss, as in the reference paper. Cyclic and ablation runs use the teacher with the highest mean validation AUC.
- **Seeds:** cyclic and ablation runs use 9930641, 115149041 and 252139603. Independent runs add 42, 123, 2024, 3407, 31415, 65537 and 8675309.

## Repository layout

| Path | Contents |
|---|---|
| `poster.pptx` | The poster |
| `training/` | The training code: `cyclic.py` (cyclic and ablation runs) and `train3d.py` (independent 3D runs, and the 3D ViT used by `cyclic.py`) |
| `logs/2d/`, `logs/3d/` | Independent single-dataset runs: one log per dataset and seed (12 × 10 and 6 × 10) |
| `logs/cyclic/` | Cyclic and ablation runs: `cyclic2d`, `cyclic3d`, `cyclic2d3d` and `ablation<dim>_<dataset>`, 3 seeds each (63 logs) |

Each log ends with that run's test table. Progress-bar lines were removed from the 2D independent logs; all other logs are unchanged.

## Training

Requirements: Python 3, PyTorch, timm, medmnist and scikit-learn. The MedMNIST `.npz` files go in one directory: the 224 × 224 2D files (`<flag>_224.npz`) and the 28³ 3D files (`<flag>.npz`). The 2D independent runs used the MedMNIST+ authors' code (`main.py` with `config_vit224.yaml`), which is not included here.

```bash
cd training
# Cyclic training: --dim 2d (12 datasets), 3d (6) or 2d3d (all 18)
python cyclic.py --dim 2d --seed 9930641 --data_path DATA --output_path OUT
# Single-dataset ablation: the same recipe on one dataset
python cyclic.py --dim 3d --datasets vesselmnist3d --exp ablation3d_vesselmnist3d --seed 9930641 --data_path DATA --output_path OUT
# Independent 3D run (MedMNIST+ recipe)
python train3d.py --dataset adrenalmnist3d --seed 42 --data_path DATA --output_path OUT
# Smoke tests: two tiny cycles plus a resume check, or a quick pass over the 6 3D datasets
python cyclic.py --smoke --dim 2d3d --data_path DATA --output_path OUT
python train3d.py --smoke --data_path DATA
```

`cyclic.py` resumes from the last finished cycle when it is rerun with the same arguments. `--eval_every_pass` also evaluates every validation set after each dataset pass, which produces the focused and unfocused learning curves (`pass_history.csv`).

## References

- J. Yang et al. MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data*, 2023.
- S. Doerrich et al. Rethinking model prototyping through the MedMNIST+ dataset collection. *Scientific Reports*, 2025.
- D. Ma et al. Foundation Ark: Accruing and reusing knowledge for superior and robust performance. *MICCAI*, 2023.
- A. Dosovitskiy et al. An image is worth 16x16 words: Transformers for image recognition at scale. *ICLR*, 2021.
