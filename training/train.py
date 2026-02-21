"""
train.py -- Training loop for facet9 TinyUNet.

Usage:
    python train.py --data ../dataset --epochs 1000 --loss direction
    python train.py --data ../dataset --resume checkpoints/latest.pt
"""

import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from model import TinyUNet
from dataset import Facet9Dataset, NUM_CLASSES, IGNORE_INDEX, DIRECTION_NAMES
from augment import augment
from loss import get_loss_fn


def get_device():
    if torch.cuda.is_available():
        # Verify CUDA is actually usable (mismatched arch will fail at runtime)
        try:
            torch.zeros(1, device='cuda')
            return torch.device('cuda')
        except Exception:
            print("CUDA available but not usable (arch mismatch?), falling back to CPU")
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def per_class_accuracy(logits, targets):
    """Compute per-class accuracy ignoring IGNORE_INDEX pixels.

    Returns:
        dict mapping class index -> accuracy (0-1), only for classes present
        in targets.
    """
    preds = logits.argmax(dim=1)
    result = {}
    for c in range(NUM_CLASSES):
        mask = targets == c
        if mask.sum() == 0:
            continue
        result[c] = (preds[mask] == c).float().mean().item()
    return result


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    total_loss = 0.0
    n_batches = 0
    for sprites, normals in loader:
        sprites = sprites.to(device)
        normals = normals.to(device)

        logits = model(sprites)
        loss = loss_fn(logits, normals)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_class_acc = {}
    class_counts = {}

    for sprites, normals in loader:
        sprites = sprites.to(device)
        normals = normals.to(device)

        logits = model(sprites)
        loss = loss_fn(logits, normals)
        total_loss += loss.item()
        n_batches += 1

        # Per-class accuracy
        acc = per_class_accuracy(logits, normals)
        for c, a in acc.items():
            all_class_acc[c] = all_class_acc.get(c, 0.0) + a
            class_counts[c] = class_counts.get(c, 0) + 1

    avg_loss = total_loss / max(n_batches, 1)
    avg_acc = {}
    for c in all_class_acc:
        avg_acc[c] = all_class_acc[c] / class_counts[c]
    return avg_loss, avg_acc


def main():
    parser = argparse.ArgumentParser(description='Train facet9 normal-map model')
    parser.add_argument('--data', type=str, default='../dataset',
                        help='Path to dataset root (contains sprites/ and normals/)')
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--warmup', type=int, default=20,
                        help='Linear LR warmup epochs')
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--loss', type=str, default='direction',
                        choices=['masked', 'balanced', 'direction'])
    parser.add_argument('--pad-to', type=int, default=64,
                        help='Pad all images to this square size (must be divisible by 8)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--out-dir', type=str, default='checkpoints',
                        help='Output directory for checkpoints')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU even if CUDA is available')
    args = parser.parse_args()

    assert args.pad_to % 4 == 0, f"--pad-to must be divisible by 4, got {args.pad_to}"

    device = torch.device('cpu') if args.cpu else get_device()
    print(f"Device: {device}")

    # Dataset
    sprite_dir = os.path.join(args.data, 'sprites')
    normal_dir = os.path.join(args.data, 'normals')

    full_dataset = Facet9Dataset(sprite_dir, normal_dir, pad_to=args.pad_to)

    # 85/15 train/val split
    n_val = max(1, int(0.15 * len(full_dataset)))
    n_train = len(full_dataset) - n_val
    train_set, val_set = random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    # Training set uses augmentation; validation does not
    # We wrap the augment function into the dataset's __getitem__ via a
    # collate approach, but simpler: just use the dataset augment_fn for
    # the training indices.
    train_dataset_aug = Facet9Dataset(
        sprite_dir, normal_dir, pad_to=args.pad_to, augment_fn=augment)
    # Re-use the same split indices
    train_set_aug = torch.utils.data.Subset(train_dataset_aug, train_set.indices)

    loader_kwargs = {'pin_memory': True} if device.type == 'cuda' else {}
    train_loader = DataLoader(train_set_aug, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, drop_last=True,
                              persistent_workers=True, **loader_kwargs)
    val_loader = DataLoader(val_set, batch_size=args.batch_size,
                            shuffle=False, num_workers=2,
                            persistent_workers=True, **loader_kwargs)

    print(f"Train: {len(train_set_aug)} samples, Val: {len(val_set)} samples")

    # Model
    model = TinyUNet().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # Loss, optimizer, scheduler
    loss_fn = get_loss_fn(args.loss).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                   weight_decay=args.weight_decay)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs - args.warmup)
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1e-6 / args.lr, total_iters=args.warmup)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[args.warmup])

    # Resume
    start_epoch = 0
    best_val_loss = float('inf')
    history = {'train_loss': [], 'val_loss': [], 'lr': []}

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1
        best_val_loss = ckpt.get('best_val_loss', float('inf'))
        history_path = os.path.join(args.out_dir, 'history.json')
        if os.path.isfile(history_path):
            with open(history_path) as f:
                history = json.load(f)
        print(f"Resumed from epoch {start_epoch}, best_val_loss={best_val_loss:.4f}")

    os.makedirs(args.out_dir, exist_ok=True)

    # Training loop
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, class_acc = validate(model, val_loader, loss_fn, device)
        scheduler.step()
        elapsed = time.time() - t0

        lr = optimizer.param_groups[0]['lr']
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['lr'].append(lr)

        # Log
        marker = ''
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            marker = ' *'
            # Save best
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_val_loss': best_val_loss,
            }, os.path.join(args.out_dir, 'best.pt'))

        print(f"Epoch {epoch:4d} | train {train_loss:.4f} | val {val_loss:.4f} | "
              f"lr {lr:.2e} | {elapsed:.1f}s{marker}")

        # Per-class accuracy every 10 epochs
        if epoch % 10 == 0 and class_acc:
            parts = []
            for c in sorted(class_acc.keys()):
                name = DIRECTION_NAMES[c] if c < len(DIRECTION_NAMES) else f"cls{c}"
                parts.append(f"{name}={class_acc[c]:.2f}")
            print(f"         per-class: {', '.join(parts)}")

        # Save latest
        torch.save({
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'best_val_loss': best_val_loss,
        }, os.path.join(args.out_dir, 'latest.pt'))

        # Save history
        with open(os.path.join(args.out_dir, 'history.json'), 'w') as f:
            json.dump(history, f)

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    print(f"Checkpoints saved to {args.out_dir}/")


if __name__ == '__main__':
    main()
