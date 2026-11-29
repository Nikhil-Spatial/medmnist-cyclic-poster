"""Ark-style cyclic training of ViT-B/16 on MedMNIST v2: the 12 2D datasets (224x224),
the 6 3D datasets (28x28x28), or all 18 together (--dim 2d | 3d | 2d3d).

3D volumes go through train3d.py's ViT3D: a Conv3d cube embedding (4x4x4 -> 343 tokens)
and its own position embedding in front of the same pretrained transformer blocks; 2D
images use the unchanged ViT path. 3D augmentation is the 3D version of the 2D one.

Mirrors base/engine.py + base/trainer.py (cyclic strategy, ema_mode=epoch):
  * one shared ViT-B/16 backbone + projector, one linear head per dataset
  * each cycle visits every dataset once, in order, for one full pass
  * student sees augmented view 1, the EMA teacher sees augmented view 2
  * loss = (1 - c) * classification + c * MSE(student features, teacher features),
    c = (m - 0.9) * 5, m = teacher momentum (cosine 0.9 -> 1 over all passes)
  * after each dataset pass the teacher is updated: t = m * t + (1 - m) * s
  * per-cycle LR: linear warmup, then cosine (Ark's WarmupCosineScheduler)
Single-dataset baseline settings are kept where Ark has none: ImageNet-21k ViT-B/16
weights (timm vit_base_patch16_224), AdamW lr 1e-4, batch 64, CE / BCE losses,
medmnist getACC / getAUC.

The ViT has LayerNorm only (no BatchNorm buffers), so the teacher is a plain EMA of
the student's parameters and the stale-BN-statistics problem of the ResNet run
cannot occur.

Each cycle the teacher and student are evaluated on all validation sets; the teacher
with the best mean validation AUC is kept. At the end the best and last teachers and
the last student are tested and compared with the single-dataset baselines.
With --eval_every_pass they are also evaluated on all validation sets after every
dataset pass (pass_history.csv, one "epoch" per pass): the points right after a
dataset's own pass are its focused curve, all points its focused + unfocused curve.
Training resumes from the last finished cycle, so a timed-out job is simply resubmitted.

    python cyclic.py --data_path DIR --output_path DIR [--dim 3d] [--seed 9930641] [--cycles 100]
    python cyclic.py --smoke --data_path DIR --output_path DIR [--dim 3d]   # 2 tiny cycles + resume
"""
import argparse
import csv
import math
import os
import random
import shutil
import struct
import sys
import time
import warnings
import zipfile
from copy import deepcopy
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from medmnist import INFO
from medmnist.evaluator import getACC, getAUC
from timm.optim import AdamW
from sklearn.exceptions import UndefinedMetricWarning
from torch.utils.data import DataLoader, Dataset

from train3d import DATASETS_3D, ViT3D  # same directory

warnings.filterwarnings('ignore', category=UndefinedMetricWarning)  # nan AUC is reported in the tables

DATASETS_2D = ['bloodmnist', 'breastmnist', 'chestmnist', 'dermamnist', 'octmnist', 'organamnist',
               'organcmnist', 'organsmnist', 'pathmnist', 'pneumoniamnist', 'retinamnist', 'tissuemnist']

# Our single-dataset ViT-B/16 runs (10 seeds, logs/2d, 2026-11-15): test (AUC, ACC) in %.
SINGLE = {
    'bloodmnist': (99.93, 98.28), 'breastmnist': (84.89, 83.78), 'chestmnist': (79.91, 94.80),
    'dermamnist': (96.41, 82.61), 'octmnist': (99.00, 88.13), 'organamnist': (99.89, 96.56),
    'organcmnist': (99.76, 94.61), 'organsmnist': (98.42, 83.15), 'pathmnist': (99.69, 95.49),
    'pneumoniamnist': (97.23, 85.05), 'retinamnist': (76.89, 51.98), 'tissuemnist': (94.75, 72.51),
    # logs/3d, train3d.py, 10 seeds (2026-11-19)
    'organmnist3d': (98.19, 79.25), 'nodulemnist3d': (81.89, 81.90), 'adrenalmnist3d': (80.79, 80.03),
    'fracturemnist3d': (66.10, 46.88), 'vesselmnist3d': (76.43, 88.27), 'synapsemnist3d': (67.70, 73.24),
}
DATASETS = {'2d': DATASETS_2D, '3d': DATASETS_3D, '2d3d': DATASETS_2D + DATASETS_3D}
MULTI_LABEL = 'multi-label, binary-class'


def is_3d(name):
    return name.endswith('3d')


# ----------------------------------------------------------------------------- data
def _array_spec(npz_path, member, cache_dir):
    """(file, offset, dtype, shape, fortran) of one array inside a MedMNIST .npz.

    Uncompressed members are memory-mapped in place. Compressed ones are extracted once
    to cache_dir (streamed, never loaded), so the 224x224 sets don't have to fit in RAM.
    """
    with zipfile.ZipFile(npz_path) as archive:
        info = archive.getinfo(member)
        if info.compress_type == zipfile.ZIP_STORED:
            path = npz_path
            with open(npz_path, 'rb') as f:
                f.seek(info.header_offset)
                name_len, extra_len = struct.unpack('<HH', f.read(30)[26:30])
                start = info.header_offset + 30 + name_len + extra_len
        else:
            path = cache_dir / member
            if not path.exists():
                cache_dir.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix('.tmp')
                with archive.open(member) as src, open(tmp, 'wb') as dst:
                    shutil.copyfileobj(src, dst, 16 << 20)
                os.replace(tmp, path)
            start = 0
    with open(path, 'rb') as f:
        f.seek(start)
        version = np.lib.format.read_magic(f)
        read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                       else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = read_header(f)
        return str(path), f.tell(), dtype, shape, fortran


class MedMNISTSplit(Dataset):
    """uint8 images (C, H, W) or volumes (1, D, H, W) + int64 labels, read lazily from a memory map."""

    def __init__(self, data_path, flag, size, split, limit=0):
        npz = Path(data_path) / (f'{flag}.npz' if size == 28 else f'{flag}_{size}.npz')
        if not npz.exists():
            raise FileNotFoundError(f'{npz} (download it with the medmnist package, size={size})')
        self.spec = _array_spec(npz, f'{split}_images.npy', Path(data_path) / 'npy' / npz.stem)
        with np.load(npz) as archive:
            self.labels = archive[f'{split}_labels'].astype(np.int64)
        self.length = min(limit, len(self.labels)) if limit else len(self.labels)
        self.images, self.volume = None, is_3d(flag)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if self.images is None:  # opened per worker process
            path, offset, dtype, shape, fortran = self.spec
            self.images = np.memmap(path, dtype=dtype, mode='r', offset=offset, shape=shape,
                                    order='F' if fortran else 'C')
        image = torch.from_numpy(np.array(self.images[index]))
        if self.volume or image.dim() == 2:  # (D, H, W) volume or grayscale (H, W) image
            image = image.unsqueeze(0)
        else:
            image = image.permute(2, 0, 1)
        return image, torch.from_numpy(self.labels[index])


def to_unit(images, device, image_size=224):
    """uint8 (B, C, s, s) -> float (B, 3, 224, 224) in [0, 1]; smaller sizes zero-padded.
    uint8 volumes (B, 1, D, H, W) -> float in [0, 1], unchanged size (as train3d.py)."""
    x = images.to(device, non_blocking=True).float().div_(255)
    if x.dim() == 5:
        return x
    if x.shape[1] == 1:
        x = x.expand(-1, 3, -1, -1)
    pad = image_size - x.shape[-1]
    if pad > 0:  # MedMNIST+ zero-pads 28/64/128 images to 224
        x = F.pad(x, (pad // 2, pad - pad // 2, pad // 2, pad - pad // 2))
    return x


def normalize(x):
    return (x - 0.5) / 0.5  # timm vit_base_patch16_224 mean/std


def jitter_intensity(x):
    """Brightness/contrast jitter (limit 0.2) on 30% of the samples (Ark)."""
    b, device = x.shape[0], x.device
    shape = (b,) + (1,) * (x.dim() - 1)
    jitter = (torch.rand(shape, device=device) < 0.3).float()
    contrast = 1 + (torch.rand(shape, device=device) * 2 - 1) * 0.2
    brightness = (torch.rand(shape, device=device) * 2 - 1) * 0.2
    mean = x.mean(tuple(range(1, x.dim())), keepdim=True)
    jittered = ((x - mean) * contrast + mean + brightness).clamp(0, 1)
    return jitter * jittered + (1 - jitter) * x


def augment(x):
    """GPU version of Ark's teacher/student augmentations (base/dataloader.py
    build_ts_transformations): random resized crop + rotation up to 10 degrees as one
    affine warp, then brightness/contrast jitter (limit 0.2) on 30% of the images.
    Volumes (B, 1, D, H, W) get the 3D version (augment3d)."""
    if x.dim() == 5:
        return augment3d(x)
    b, device = x.shape[0], x.device
    area = torch.empty(b, device=device).uniform_(0.6, 1.0)
    ratio = torch.empty(b, device=device).uniform_(math.log(3 / 4), math.log(4 / 3)).exp()
    w, h = (area * ratio).sqrt().clamp(max=1), (area / ratio).sqrt().clamp(max=1)
    tx = (torch.rand(b, device=device) * 2 - 1) * (1 - w)
    ty = (torch.rand(b, device=device) * 2 - 1) * (1 - h)
    angle = (torch.rand(b, device=device) * 2 - 1) * math.radians(10)
    cos, sin = angle.cos(), angle.sin()
    theta = torch.stack([torch.stack([w * cos, -h * sin, tx], 1),
                         torch.stack([w * sin, h * cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    return jitter_intensity(x)


def augment3d(x):
    """3D version of augment(): random resized crop of 60-100% of the volume (aspect
    3/4-4/3 between the in-plane axes) + in-plane (H-W) rotation up to 10 degrees as one
    trilinear affine warp, then the same brightness/contrast jitter."""
    b, device = x.shape[0], x.device
    volume = torch.empty(b, device=device).uniform_(0.6, 1.0)
    ratio = torch.empty(b, device=device).uniform_(math.log(3 / 4), math.log(4 / 3)).exp()
    side = volume ** (1 / 3)  # edge fraction of a cube with that volume
    w, h, d = (side * ratio.sqrt()).clamp(max=1), (side / ratio.sqrt()).clamp(max=1), side
    tx, ty, tz = ((torch.rand(b, device=device) * 2 - 1) * (1 - s) for s in (w, h, d))
    angle = (torch.rand(b, device=device) * 2 - 1) * math.radians(10)
    cos, sin, zero = angle.cos(), angle.sin(), torch.zeros(b, device=device)
    # affine_grid on 5D input: rows/columns are (x=W, y=H, z=D); rotation about the D axis.
    theta = torch.stack([torch.stack([w * cos, -h * sin, zero, tx], 1),
                         torch.stack([w * sin, h * cos, zero, ty], 1),
                         torch.stack([zero, zero, d, tz], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    return jitter_intensity(x)


# ---------------------------------------------------------------------------- model
class ArkViT(nn.Module):
    """ViT-B/16 backbone -> projector -> one head per dataset (as ArkSwinTransformer).
    With volume_size set, the backbone is train3d.py's ViT3D: 2D images take the plain
    ViT path, (B, 1, D, H, W) volumes the cube embedding; the blocks are shared."""

    def __init__(self, num_classes_list, projector_features=1376, pretrained=True, volume_size=None, patch_size=4):
        super().__init__()
        if volume_size:
            self.backbone = ViT3D(0, volume_size, patch_size, pretrained=pretrained)
            features = self.backbone.vit.num_features
        else:  # 2D only: plain timm ViT (keeps the state-dict keys of the 2D cyclic runs)
            self.backbone = timm.create_model('vit_base_patch16_224', pretrained=pretrained, num_classes=0)
            features = self.backbone.num_features
        self.projector = nn.Identity()
        if projector_features:
            self.projector = nn.Linear(features, projector_features)
            features = projector_features
        self.omni_heads = nn.ModuleList(nn.Linear(features, n) for n in num_classes_list)

    def forward(self, x, head_n):
        features = self.projector(self.backbone(x))  # class token after the final LayerNorm
        return features, self.omni_heads[head_n](features)


@torch.no_grad()
def ema_update_teacher(student, teacher, momentum):
    for s, t in zip(student.parameters(), teacher.parameters()):
        t.mul_(momentum).add_(s.detach(), alpha=1 - momentum)
    for s, t in zip(student.buffers(), teacher.buffers()):  # none in a ViT; kept for safety
        t.copy_(s)


def cosine_scheduler(base_value, final_value, epochs, niter_per_ep):
    """base/utils.py cosine_scheduler without warmup (as Ark builds the momentum schedule)."""
    iters = np.arange(epochs * niter_per_ep)
    return final_value + 0.5 * (base_value - final_value) * (1 + np.cos(np.pi * iters / len(iters)))


def learning_rate(cycle, args):
    """Ark's WarmupCosineScheduler: linear warmup over the first cycles, then cosine."""
    if cycle < args.warmup_cycles:
        return args.warmup_lr + (args.lr - args.warmup_lr) * cycle / max(1, args.warmup_cycles - 1)
    progress = (cycle - args.warmup_cycles + 1) / max(1, args.cycles - args.warmup_cycles)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))


def classification_loss(logits, labels, task):
    if task == MULTI_LABEL:
        return F.binary_cross_entropy_with_logits(logits, labels.float())
    return F.cross_entropy(logits, labels.view(-1))


def require_finite(context, **values):
    bad = [name for name, value in values.items() if not torch.isfinite(value).all()]
    if bad:
        raise FloatingPointError(f'{context}: nonfinite {", ".join(bad)}')


# ------------------------------------------------------------------------- training
def train_pass(student, teacher, loader, head, task, optimizer, coff, args, context):
    student.train()
    teacher.eval()
    totals, seen, start = np.zeros(3), 0, time.time()
    for step, (images, labels) in enumerate(loader, 1):
        x = to_unit(images, args.device)
        labels = labels.to(args.device, non_blocking=True)
        student_view, teacher_view = normalize(augment(x)), normalize(augment(x))
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.amp):
            with torch.no_grad():
                teacher_features, _ = teacher(teacher_view, head)
            student_features, logits = student(student_view, head)
        loss_cls = classification_loss(logits.float(), labels, task)
        loss_const = F.mse_loss(student_features.float(), teacher_features.float())
        loss = (1 - coff) * loss_cls + coff * loss_const
        require_finite(f'{context} batch {step}', loss_cls=loss_cls, loss_const=loss_const)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip_grad:
            torch.nn.utils.clip_grad_norm_(student.parameters(), args.clip_grad, error_if_nonfinite=True)
        optimizer.step()
        n = labels.shape[0]
        totals += n * np.array([loss.item(), loss_cls.item(), loss_const.item()])
        seen += n
        if step % args.print_freq == 0 or step == len(loader):
            print(f'\t{context} [{step}/{len(loader)}] loss {totals[0] / seen:.4f} cls {totals[1] / seen:.4f} '
                  f'cons {totals[2] / seen:.5f} | {seen / (time.time() - start):.0f} img/s', flush=True)
    return totals / seen


@torch.no_grad()
def evaluate(model, loader, head, task, args):
    model.eval()
    loss_sum, y_true, y_score = 0.0, [], []
    for images, labels in loader:
        x = normalize(to_unit(images, args.device))
        labels = labels.to(args.device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.amp):
            _, logits = model(x, head)
        logits = logits.float()
        loss_sum += classification_loss(logits, labels, task).item() * labels.shape[0]
        y_score.append((torch.sigmoid(logits) if task == MULTI_LABEL else torch.softmax(logits, 1)).cpu())
        y_true.append(labels.cpu())
    y_true, y_score = torch.cat(y_true).numpy(), torch.cat(y_score).numpy()
    return loss_sum / len(y_true), getACC(y_true, y_score, task), getAUC(y_true, y_score, task)


def evaluate_all(model, loaders, datasets, args):
    return {name: evaluate(model, loaders[name], i, INFO[name]['task'], args) for i, name in enumerate(datasets)}


def save_atomic(obj, path):
    tmp = Path(str(path) + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def trim_history(path, start_cycle):
    """Drop rows written after the checkpoint we resume from (a job killed mid-cycle leaves some)."""
    if not path.exists():
        return
    if start_cycle == 0:
        path.unlink()
        return
    with open(path, newline='') as f:
        rows = list(csv.reader(f))
    with open(path, 'w', newline='') as f:
        csv.writer(f).writerows([rows[0]] + [r for r in rows[1:] if int(r[0]) <= start_cycle])


def write_history(path, header, rows):
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(header)
        writer.writerows(rows)


def run(args):
    datasets = args.datasets
    tasks = [INFO[name]['task'] for name in datasets]
    num_classes = [len(INFO[name]['label']) for name in datasets]
    out = Path(args.output_path) / f'{args.exp}_seed{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    print(f'CYCLIC RUN exp={args.exp} seed={args.seed} cycles={args.cycles} datasets={",".join(datasets)}\n'
          f'\toutput={out}\n\targs={vars(args)}', flush=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    splits = {split: {name: MedMNISTSplit(args.data_path, name, args.size3d if is_3d(name) else args.size,
                                          split, args.limit) for name in datasets}
              for split in ('train', 'val', 'test')}
    for name in datasets:
        print(f'\t{name:15s} {tasks[datasets.index(name)]:26s} classes {num_classes[datasets.index(name)]:2d} '
              f'train/val/test {len(splits["train"][name])}/{len(splits["val"][name])}/{len(splits["test"][name])}')
    loader_args = dict(num_workers=args.workers, pin_memory=args.device.startswith('cuda'))
    eval_loaders = {split: {name: DataLoader(ds, batch_size=args.batch_size_eval, **loader_args)
                            for name, ds in splits[split].items()} for split in ('val', 'test')}

    volume_size = args.size3d if any(is_3d(name) for name in datasets) else None
    student = ArkViT(num_classes, args.projector_features, pretrained=not args.no_pretrained,
                     volume_size=volume_size, patch_size=args.patch3d).to(args.device)
    teacher = deepcopy(student)
    for p in teacher.parameters():
        p.requires_grad_(False)
    optimizer = AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    momentum_schedule = cosine_scheduler(args.momentum_teacher, 1, args.cycles, len(datasets))

    last_path, best_path = out / 'last.pth', out / 'best_teacher.pth'
    start_cycle, best_auc, best_cycle = 0, -1.0, 0
    if last_path.exists():
        state = torch.load(last_path, map_location='cpu', weights_only=False)
        if state['datasets'] != datasets or state['cycles'] != args.cycles:
            raise ValueError(f'{last_path} was trained with other datasets/cycles; use another --exp')
        student.load_state_dict(state['student'])
        teacher.load_state_dict(state['teacher'])
        optimizer.load_state_dict(state['optimizer'])
        start_cycle, best_auc, best_cycle = state['cycle'], state['best_auc'], state['best_cycle']
        torch.set_rng_state(state['rng']['torch'])
        if torch.cuda.is_available() and state['rng']['cuda'] is not None:
            torch.cuda.set_rng_state_all(state['rng']['cuda'])
        np.random.set_state(state['rng']['numpy'])
        random.setstate(state['rng']['python'])
        print(f'RESUMED after cycle {start_cycle} (best mean val AUC {best_auc:.4f} at cycle {best_cycle})', flush=True)

    history, pass_history = out / 'val_history.csv', out / 'pass_history.csv'
    trim_history(history, start_cycle)
    trim_history(pass_history, start_cycle)
    run_start, cycles_this_job = time.time(), 0
    for cycle in range(start_cycle, args.cycles):
        cycle_start = time.time()
        lr = learning_rate(cycle, args)
        for group in optimizer.param_groups:
            group['lr'] = lr
        for i, name in enumerate(datasets):
            momentum = float(momentum_schedule[cycle * len(datasets) + i])
            coff = (momentum - 0.9) * 5  # Ark: weight of the consistency loss
            order = torch.randperm(len(splits['train'][name]),
                                   generator=torch.Generator().manual_seed(args.seed * 1000 + cycle * 50 + i))
            loader = DataLoader(splits['train'][name], batch_size=args.batch_size, sampler=order.tolist(),
                                **loader_args)
            context = f'cycle {cycle + 1}/{args.cycles} {name} head={i} lr={lr:.2e} m={momentum:.5f} w_cons={coff:.3f}'
            train_pass(student, teacher, loader, i, tasks[i], optimizer, coff, args, context)
            ema_update_teacher(student, teacher, momentum)
            if args.eval_every_pass:
                # Every dataset after training on `name`: the focused (dataset == name) and
                # unfocused points of the per-epoch curves; epoch = dataset passes so far.
                pass_start, epoch = time.time(), cycle * len(datasets) + i + 1
                val = {'teacher': evaluate_all(teacher, eval_loaders['val'], datasets, args),
                       'student': evaluate_all(student, eval_loaders['val'], datasets, args)}
                write_history(pass_history, ['cycle', 'epoch', 'trained', 'model', 'dataset', 'val_loss', 'val_acc',
                                             'val_auc'],
                              [[cycle + 1, epoch, name, m, d, f'{loss:.5f}', f'{acc:.5f}', f'{auc:.5f}']
                               for m, res in val.items() for d, (loss, acc, auc) in res.items()])
                print(f'PASS {epoch} (cycle {cycle + 1}, after {name}) val AUC teacher ' +
                      ' '.join(f'{d.replace("mnist", "")}={res[2]:.4f}' for d, res in val['teacher'].items()) +
                      f' | {time.time() - pass_start:.0f}s', flush=True)

        if not args.eval_every_pass:  # with it, the last pass already evaluated this exact model
            val = {'teacher': evaluate_all(teacher, eval_loaders['val'], datasets, args),
                   'student': evaluate_all(student, eval_loaders['val'], datasets, args)}
        write_history(history, ['cycle', 'model', 'dataset', 'val_loss', 'val_acc', 'val_auc'],
                      [[cycle + 1, m, d, f'{loss:.5f}', f'{acc:.5f}', f'{auc:.5f}']
                       for m, res in val.items() for d, (loss, acc, auc) in res.items()])
        # nanmean: AUC is undefined (nan) when a split lacks a class, e.g. tiny --limit subsets.
        mean_auc = {m: float(np.nanmean([r[2] for r in res.values()])) for m, res in val.items()}
        if mean_auc['teacher'] > best_auc or not best_path.exists():
            best_auc, best_cycle = mean_auc['teacher'], cycle + 1
            save_atomic({'model': teacher.state_dict(), 'cycle': cycle + 1, 'datasets': datasets}, best_path)
        print(f'CYCLE {cycle + 1} val AUC teacher ' +
              ' '.join(f'{name.replace("mnist", "")}={res[2]:.4f}' for name, res in val['teacher'].items()) +
              f' | mean teacher {mean_auc["teacher"]:.4f} student {mean_auc["student"]:.4f} '
              f'| best {best_auc:.4f} @ {best_cycle} | {time.time() - cycle_start:.0f}s', flush=True)
        save_atomic({'student': student.state_dict(), 'teacher': teacher.state_dict(),
                     'optimizer': optimizer.state_dict(), 'cycle': cycle + 1, 'cycles': args.cycles,
                     'datasets': datasets, 'best_auc': best_auc, 'best_cycle': best_cycle,
                     'rng': {'torch': torch.get_rng_state(),
                             'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                             'numpy': np.random.get_state(), 'python': random.getstate()}}, last_path)
        cycles_this_job += 1
        if args.stop_after and cycles_this_job >= args.stop_after:
            print(f'Stopping after {cycles_this_job} cycle(s) as requested; resubmit to continue.', flush=True)
            return None

    # Test: best-val teacher (model selection), last teacher, last student.
    best_teacher = deepcopy(teacher)
    best_teacher.load_state_dict(torch.load(best_path, map_location=args.device, weights_only=False)['model'])
    models = {f'teacher_best(c{best_cycle})': best_teacher, f'teacher_last(c{args.cycles})': teacher,
              f'student_last(c{args.cycles})': student}
    test = {label: evaluate_all(model, eval_loaders['test'], datasets, args) for label, model in models.items()}
    with open(out / 'test_results.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'dataset', 'test_acc', 'test_auc'])
        for label, results in test.items():
            for name, (_, acc, auc) in results.items():
                writer.writerow([label, name, f'{acc:.5f}', f'{auc:.5f}'])
    print('\nTEST (%)  AUC / ACC, delta vs single-dataset ViT-B/16 (10-seed mean)')
    header = f'{"dataset":16s}' + ''.join(f'{label:>33s}' for label in test) + f'{"single":>16s}'
    print(header)
    for name in datasets:
        auc_single, acc_single = SINGLE.get(name, (float('nan'), float('nan')))
        row = f'{name:16s}'
        for results in test.values():
            _, acc, auc = results[name]
            row += f'{100 * auc:8.2f} ({100 * auc - auc_single:+6.2f}) {100 * acc:7.2f} ({100 * acc - acc_single:+6.2f})'
        print(row + f'{auc_single:8.2f} {acc_single:7.2f}')
    print(f'CYCLIC DONE in {time.time() - run_start:.0f}s this job; results in {out}', flush=True)
    return test


def check_augment_and_model():
    """Shape/randomness checks of both augmentations and both backbone paths (no data needed)."""
    for x in (torch.rand(4, 3, 224, 224), torch.rand(4, 1, 28, 28, 28)):
        a = augment(x)
        assert a.shape == x.shape and not torch.equal(a, augment(x)), f'augment wrong for {tuple(x.shape)}'
        assert 0 <= a.min() and a.max() <= 1, 'augment left [0, 1]'
    # Identity warp + no jitter must give back the input (checks the 3D affine axis order).
    volume = torch.rand(2, 1, 28, 28, 28)
    theta = torch.tensor([[1., 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]).expand(2, 3, 4)
    same = F.grid_sample(volume, F.affine_grid(theta, list(volume.shape), align_corners=False),
                         mode='bilinear', align_corners=False)
    assert torch.allclose(same, volume, atol=1e-5), '3D identity warp changed the volume'
    model = ArkViT([2, 11], 64, pretrained=False, volume_size=28).eval()
    with torch.no_grad():
        f2, l2 = model(torch.rand(2, 3, 224, 224), 0)
        f3, l3 = model(normalize(torch.rand(2, 1, 28, 28, 28)), 1)
    assert f2.shape == f3.shape == (2, 64) and l2.shape == (2, 2) and l3.shape == (2, 11), 'model shapes wrong'


def smoke(args):
    """Two tiny cycles over every dataset, interrupted after cycle 1 and resumed."""
    args.cycles, args.warmup_cycles, args.limit = 2, 1, args.limit or 32
    args.print_freq, args.exp = 1, 'smoke'
    shutil.rmtree(Path(args.output_path) / f'smoke_seed{args.seed}', ignore_errors=True)

    model = ArkViT([2, 14], pretrained=False)
    teacher = deepcopy(model)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema_update_teacher(model, teacher, 0.9)
    p_s, p_t = next(model.parameters()), next(teacher.parameters())
    assert torch.allclose(p_t, 0.9 * (p_s - 1.0) + 0.1 * p_s), 'EMA update wrong'
    check_augment_and_model()
    print('PASS: EMA update, 2D/3D augmentation, 2D/3D model paths', flush=True)

    assert run(argparse.Namespace(**{**vars(args), 'stop_after': 1})) is None
    test = run(argparse.Namespace(**{**vars(args), 'stop_after': 0}))
    assert test is not None and all(len(results) == len(args.datasets) for results in test.values())
    out = Path(args.output_path) / f'smoke_seed{args.seed}'
    n = len(args.datasets)
    with open(out / 'val_history.csv', newline='') as f:
        assert len(list(csv.reader(f))) == 1 + args.cycles * 2 * n, 'val_history.csv rows wrong'
    if args.eval_every_pass:  # one row per epoch (= dataset pass) x model x dataset, none duplicated by the resume
        with open(out / 'pass_history.csv', newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == args.cycles * n * 2 * n, f'pass_history.csv has {len(rows)} rows'
        assert sorted({int(r['epoch']) for r in rows}) == list(range(1, args.cycles * n + 1)), 'epochs wrong'
        print(f'PASS: pass_history.csv has {len(rows)} rows for {args.cycles * n} epochs', flush=True)
    print('SMOKE TEST PASSED', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--output_path', required=True)
    parser.add_argument('--dim', choices=sorted(DATASETS), default='2d',
                        help='dataset group: 12 2D, 6 3D, or all 18 (2D first, then 3D)')
    parser.add_argument('--exp', help='run name (default cyclic<dim>); output in <output_path>/<exp>_seed<seed>')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS['2d3d'],
                        help='visit order (default: all datasets of --dim)')
    parser.add_argument('--seed', type=int, default=9930641)
    parser.add_argument('--size', type=int, default=224, help='MedMNIST+ image size (28/64/128 are zero-padded)')
    parser.add_argument('--size3d', type=int, default=28, help='3D volume edge length (28 = MedMNIST v2)')
    parser.add_argument('--patch3d', type=int, default=4, help='3D cube edge; 28/4 -> 343 tokens')
    parser.add_argument('--cycles', type=int, default=100)
    parser.add_argument('--warmup_cycles', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--warmup_lr', type=float, default=1e-6)
    parser.add_argument('--min_lr', type=float, default=1e-6)
    parser.add_argument('--weight_decay', type=float, default=0.01, help='timm AdamW default, as the baseline')
    parser.add_argument('--momentum_teacher', type=float, default=0.9)
    parser.add_argument('--projector_features', type=int, default=1376)
    parser.add_argument('--clip_grad', type=float, default=None)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--batch_size_eval', type=int, default=256)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--no_amp', dest='amp', action='store_false', help='disable bf16 autocast')
    parser.add_argument('--limit', type=int, default=0, help='use only the first N samples per split')
    parser.add_argument('--print_freq', type=int, default=200)
    parser.add_argument('--stop_after', type=int, default=0, help='exit after N cycles in this job')
    parser.add_argument('--no_pretrained', action='store_true')
    parser.add_argument('--eval_every_pass', action='store_true',
                        help='also evaluate teacher and student on every val set after each dataset pass '
                             '(pass_history.csv: focused / unfocused curves); ~2x slower for 2D')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    args.datasets = args.datasets or DATASETS[args.dim]
    args.exp = args.exp or f'cyclic{args.dim}'
    args.amp = args.amp and args.device.startswith('cuda')
    smoke(args) if args.smoke else run(args)
    sys.exit(0)
