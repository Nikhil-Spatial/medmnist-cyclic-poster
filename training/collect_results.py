"""Summarize the ViT-B/16 MedMNIST v2 runs: mean +- std of test ACC/AUC per dataset.

    python medmnistplus/collect_results.py [log_dir]

Reads every log under log_dir (logs/2d/<dataset>/*.log, logs/3d/<dataset>/*.log),
takes the last ACC/AUC lines of finished runs (the test-set evaluation) and
compares 2D results with Doerrich et al. 2025 (ViT-B/16, end-to-end, 224x224,
3 seeds). The paper has no ViT results for the 3D datasets.
"""
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

LOG_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else
               "/scratch/nugra/rethinking-model-prototyping-MedMNISTPlus/logs")

# Paper (Supplementary Tables S1-S12) -> (ACC mean, std, AUC mean, std), in %.
PAPER = {
    "bloodmnist": (98.43, 0.09, 99.93, 0.01),
    "breastmnist": (83.76, 1.09, 86.18, 0.26),
    "chestmnist": (94.79, 0.05, 80.08, 0.14),
    "dermamnist": (82.31, 1.36, 96.28, 0.67),
    "octmnist": (90.13, 0.39, 99.12, 0.15),
    "organamnist": (96.93, 0.43, 99.91, 0.02),
    "organcmnist": (94.02, 0.45, 99.78, 0.04),
    "organsmnist": (82.50, 0.60, 98.31, 0.18),
    "pathmnist": (95.82, 0.25, 99.64, 0.10),
    "pneumoniamnist": (86.11, 3.57, 96.33, 0.51),
    "retinamnist": (55.08, 2.05, 78.58, 2.32),
    "tissuemnist": (72.89, 0.70, 94.84, 0.16),
}
DATASETS_3D = ["organmnist3d", "nodulemnist3d", "adrenalmnist3d",
               "fracturemnist3d", "vesselmnist3d", "synapsemnist3d"]

results = defaultdict(dict)  # dataset -> seed -> (acc, auc); one entry per seed
unfinished = []
for log in sorted(LOG_DIR.rglob("*.log")):
    text = log.read_text(errors="replace")
    run = re.search(r"^RUN dataset=(\S+) seed=(\d+)", text, re.M)
    if not run:
        continue  # slurm stubs, smoke tests
    accs = re.findall(r"^\s*ACC: ([\d.]+)", text, re.M)
    aucs = re.findall(r"^\s*AUC: ([\d.]+)", text, re.M)
    if "Finished current run" not in text or not accs or not aucs:
        unfinished.append(str(log.relative_to(LOG_DIR)))
        continue
    results[run.group(1)][run.group(2)] = (100 * float(accs[-1]), 100 * float(aucs[-1]))


def fmt(values):
    if not values:
        return "-"
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.2f}±{std:.2f}"


def table(title, names):
    print(f"\n{title}")
    print(f"{'dataset':<16}{'runs':>5}  {'AUC ours':>12} {'AUC paper':>12}  {'ACC ours':>12} {'ACC paper':>12}")
    for name in names:
        runs = list(results.get(name, {}).values())
        paper = PAPER.get(name)
        acc_paper = f"{paper[0]:.2f}±{paper[1]:.2f}" if paper else "-"
        auc_paper = f"{paper[2]:.2f}±{paper[3]:.2f}" if paper else "-"
        print(f"{name:<16}{len(runs):>5}  {fmt([r[1] for r in runs]):>12} {auc_paper:>12}"
              f"  {fmt([r[0] for r in runs]):>12} {acc_paper:>12}")


table("2D: ViT-B/16 end-to-end, 224x224 (paper: Doerrich et al. 2025, 3 seeds)", PAPER)
table("3D: ViT-B/16 with cubic patch embedding, 28^3 (no published ViT baseline)", DATASETS_3D)
if unfinished:
    print(f"\nUnfinished or failed ({len(unfinished)}): " + ", ".join(unfinished))
