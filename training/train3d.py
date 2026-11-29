"""ViT-B/16 on the MedMNIST v2 3D datasets.

Training protocol copied from the 2D MedMNIST+ baseline (Doerrich et al. 2025,
train.py/evaluate.py): AdamW lr 1e-4, one-cycle cosine schedule, up to 100
epochs, early stopping after 5 epochs without val-loss improvement, the
best-val model evaluated on the test split, ACC/AUC from medmnist.evaluator.

3D support follows UniMiSS+'s switchable patch embedding: 2D and 3D inputs get
their own patch embedding and position embedding and share the transformer
blocks (here the ImageNet-pretrained ViT-B/16 blocks).

    python train3d.py --dataset adrenalmnist3d --seed 42 --data_path ... --output_path ...
    python train3d.py --smoke --data_path ...      # quick check of all 6 datasets
"""
import argparse
import random
import time
from copy import deepcopy
from pathlib import Path

import medmnist
import numpy as np
import timm
import torch
import torch.nn as nn
from medmnist import INFO
from medmnist.evaluator import getACC, getAUC
from timm.layers import trunc_normal_
from timm.optim import AdamW
from timm.scheduler import CosineLRScheduler
from torch.utils.data import DataLoader, Subset

DATASETS_3D = ['organmnist3d', 'nodulemnist3d', 'adrenalmnist3d',
               'fracturemnist3d', 'vesselmnist3d', 'synapsemnist3d']


class ViT3D(nn.Module):
    """ViT-B/16 that accepts 2D images (B, 3, 224, 224) or 3D volumes (B, 1, D, H, W).

    2D inputs run through the unchanged timm ViT. 3D inputs are cut into cubic
    patches by a Conv3d, get their own learned position embedding (+1 slot for
    the class token), and then go through the same pretrained blocks and head.
    """

    def __init__(self, num_classes, volume_size=28, patch_size=4, pretrained=True):
        super().__init__()
        if volume_size % patch_size:
            raise ValueError(f'volume_size {volume_size} not divisible by patch_size {patch_size}')
        self.vit = timm.create_model('vit_base_patch16_224', pretrained=pretrained,
                                     num_classes=num_classes)
        dim = self.vit.embed_dim
        self.patch_embed3d = nn.Conv3d(1, dim, kernel_size=patch_size, stride=patch_size)
        num_patches = (volume_size // patch_size) ** 3
        self.pos_embed3d = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        trunc_normal_(self.pos_embed3d, std=.02)  # as UniMiSS+ initialises its 3D position embeddings

    def forward(self, x):
        if x.dim() == 4:
            return self.vit(x)
        x = self.patch_embed3d(x).flatten(2).transpose(1, 2)  # (B, num_cubes, dim)
        cls_token = self.vit.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1) + self.pos_embed3d
        x = self.vit.norm_pre(self.vit.pos_drop(x))
        x = self.vit.norm(self.vit.blocks(x))
        return self.vit.forward_head(x)


def make_loaders(config, generator):
    data_class = getattr(medmnist, INFO[config.dataset]['python_class'])
    loaders = {}
    for split in ('train', 'val', 'test'):
        dataset = data_class(split=split, download=False, size=config.size, root=config.data_path)
        if config.limit:
            dataset = Subset(dataset, range(min(config.limit, len(dataset))))
        loaders[split] = DataLoader(dataset, shuffle=split == 'train', num_workers=config.workers,
                                    batch_size=config.batch_size if split == 'train' else config.batch_size_eval,
                                    generator=generator)
    return loaders


def to_device(images, labels, device):
    # medmnist 3D items are float64 volumes in [0, 1], shape (1, D, H, W); labels (1,).
    images = ((images.float() - 0.5) / 0.5).to(device)
    return images, labels.squeeze(1).long().to(device)


@torch.no_grad()
def evaluate(model, loader, criterion, task, device):
    model.eval()
    total_loss, y_true, y_score = 0.0, [], []
    for images, labels in loader:
        images, labels = to_device(images, labels, device)
        outputs = model(images)
        total_loss += criterion(outputs, labels).item()
        y_true.append(labels.float().unsqueeze(1).cpu())
        y_score.append(torch.softmax(outputs, dim=1).cpu())
    y_true, y_score = torch.cat(y_true).numpy(), torch.cat(y_score).numpy()
    return total_loss / len(loader), getACC(y_true, y_score, task), getAUC(y_true, y_score, task)


def run(config):
    start = time.time()
    info = INFO[config.dataset]
    task, num_classes = info['task'], len(info['label'])
    if task == 'multi-label, binary-class':
        raise ValueError('all MedMNIST 3D tasks are single-label')
    print(f'\tRun Details: dataset={config.dataset} size={config.size} patch={config.patch_size} '
          f'seed={config.seed} task={task} classes={num_classes}', flush=True)

    torch.manual_seed(config.seed)
    random.seed(config.seed)
    np.random.seed(config.seed)
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)  # same as the 2D code; also makes attention deterministic

    loaders = make_loaders(config, generator)
    model = ViT3D(num_classes, config.size, config.patch_size, pretrained=not config.no_pretrained).to(config.device)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate)
    scheduler = CosineLRScheduler(optimizer, t_initial=config.epochs, cycle_limit=1, t_in_epochs=True)
    criterion = nn.CrossEntropyLoss()

    best_loss, best_epoch, best_model, epochs_no_improve = np.inf, 0, deepcopy(model), 0
    for epoch in range(config.epochs):
        epoch_start = time.time()
        model.train()
        train_loss = 0.0
        for images, labels in loaders['train']:
            images, labels = to_device(images, labels, config.device)
            loss = criterion(model(images), labels)
            train_loss += loss.item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        scheduler.step(epoch=epoch)

        val_loss, acc, auc = evaluate(model, loaders['val'], criterion, task, config.device)
        if val_loss < best_loss:
            best_loss, best_epoch, best_model, epochs_no_improve = val_loss, epoch, deepcopy(model), 0
        else:
            epochs_no_improve += 1
        print(f'\t\tEpoch {epoch}: train loss {train_loss / len(loaders["train"]):.4f} | val loss {val_loss:.4f} '
              f'ACC {acc:.4f} AUC {auc:.4f} | best epoch {best_epoch} | {time.time() - epoch_start:.1f}s', flush=True)
        if epochs_no_improve == config.patience:
            print('\tEarly stopping!', flush=True)
            break

    if config.output_path:
        Path(config.output_path).mkdir(parents=True, exist_ok=True)
        name = f'{config.output_path}/{config.dataset}_{config.size}_endToEnd_vit3d_p{config.patch_size}_s{config.seed}'
        torch.save(best_model.state_dict(), f'{name}_best.pth')

    # Same final lines as the authors' 2D evaluate.py, so one collector reads both.
    _, acc, auc = evaluate(best_model, loaders['test'], criterion, task, config.device)
    print('\tRun the evaluation ...')
    print(f'\t\t\tACC: {acc}')
    print(f'\t\t\tAUC: {auc}')
    print('\tFinished current run.')
    print(f'\tElapsed time: {time.time() - start:.1f}s', flush=True)


def smoke(config):
    """Check the 2D path is the plain ViT, then train/evaluate briefly on every 3D dataset."""
    torch.manual_seed(0)
    model = ViT3D(2, config.size, config.patch_size, pretrained=not config.no_pretrained).eval()
    image = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.equal(model(image), model.vit(image)), '2D path changed'
        assert model(torch.randn(2, 1, config.size, config.size, config.size)).shape == (2, 2)
    print(f'PASS: 2D input = unchanged ViT; 3D input -> {(config.size // config.patch_size) ** 3} cube tokens', flush=True)
    for name in DATASETS_3D:
        run(argparse.Namespace(**{**vars(config), 'dataset': name, 'epochs': 1, 'limit': config.limit or 128,
                                  'output_path': None}))
        print(f'PASS: {name}', flush=True)
    print('SMOKE TEST PASSED', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=DATASETS_3D)
    parser.add_argument('--seed', type=int, default=9930641)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--output_path')
    parser.add_argument('--size', type=int, default=28, help='volume edge length (28 = MedMNIST v2)')
    parser.add_argument('--patch_size', type=int, default=4, help='cube edge; 28/4 -> 7x7x7 = 343 tokens')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--batch_size_eval', type=int, default=256)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--limit', type=int, default=0, help='use only the first N samples per split')
    parser.add_argument('--no_pretrained', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        smoke(args)
    elif args.dataset:
        run(args)
    else:
        parser.error('--dataset is required unless --smoke')
