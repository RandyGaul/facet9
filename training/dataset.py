"""
dataset.py -- Data loader for facet9 sprite/normal-map pairs.

Loads matching PNG pairs, premultiplies alpha on sprites, converts
normal-map RGB values to class indices 0-8, and pads to a fixed size
for batching.
"""

import os
import math
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

IGNORE_INDEX = -1
NUM_CLASSES = 9

# Default 9-direction normal-map palette, read from normals.png.
# Index layout on a 3x3 grid:
#   5(UL)  1(U)   6(UR)
#   3(L)   0(F)   4(R)
#   7(DL)  2(D)   8(DR)
#
# The 3x3 normals.png pixel (row, col) maps to direction indices as:
#   (0,0)=UL  (0,1)=U   (0,2)=UR
#   (1,0)=L   (1,1)=F   (1,2)=R
#   (2,0)=DL  (2,1)=D   (2,2)=DR
PALETTE = [
    (122, 122, 255),  # 0: Forward   -- grid (1,1)
    (118, 202, 255),  # 1: Up        -- grid (0,1)
    (119,  48, 255),  # 2: Down      -- grid (2,1)
    ( 51, 126, 255),  # 3: Left      -- grid (1,0)
    (200, 119, 255),  # 4: Right     -- grid (1,2)
    ( 47, 200, 255),  # 5: Up-Left   -- grid (0,0)
    (198, 200, 255),  # 6: Up-Right  -- grid (0,2)
    ( 47,  52, 255),  # 7: Down-Left -- grid (2,0)
    (207,  47, 255),  # 8: Down-Right-- grid (2,2)
]

PALETTE_ARRAY = np.array(PALETTE, dtype=np.float32)  # (9, 3)

DIRECTION_NAMES = [
    "Forward", "Up", "Down", "Left", "Right",
    "Up-Left", "Up-Right", "Down-Left", "Down-Right",
]


def rgb_to_class_index(rgb_image, alpha=None):
    """Convert an RGB normal-map image to a class-index map.

    Args:
        rgb_image: (H, W, 3) uint8 numpy array
        alpha: optional (H, W) uint8 numpy array; only opaque pixels are checked

    Returns:
        (H, W) int64 numpy array with values in 0..8 or -1 for transparent.
        Transparent pixels should already be handled by the caller (alpha check).
    """
    h, w, _ = rgb_image.shape
    flat = rgb_image.reshape(-1, 3).astype(np.float32)

    # Euclidean distance to each palette entry
    diffs = flat[:, None, :] - PALETTE_ARRAY[None, :, :]  # (N, 9, 3)
    dists = (diffs ** 2).sum(axis=2)                       # (N, 9)
    indices = dists.argmin(axis=1).astype(np.int64)        # (N,)

    # Warn about opaque pixels far from any palette color
    min_dists = dists.min(axis=1)
    max_allowed = 30.0 ** 2 * 3  # generous threshold
    if alpha is not None:
        opaque = alpha.reshape(-1) >= 128
        off_palette = ((min_dists > max_allowed) & opaque).sum()
        total = opaque.sum()
    else:
        off_palette = (min_dists > max_allowed).sum()
        total = flat.shape[0]
    if off_palette > 0:
        pct = 100.0 * off_palette / total
        print(f"  Warning: {off_palette}/{total} pixels ({pct:.1f}%) far from palette")

    return indices.reshape(h, w)


def load_sprite(path):
    """Load a sprite PNG and premultiply alpha.

    Returns:
        sprite: (4, H, W) float32 tensor, premultiplied RGBA in [0, 1]
    """
    img = Image.open(path).convert('RGBA')
    arr = np.array(img, dtype=np.float32) / 255.0  # (H, W, 4)
    alpha = arr[:, :, 3:4]
    arr[:, :, :3] *= alpha  # premultiply
    return torch.from_numpy(arr.transpose(2, 0, 1))  # (4, H, W)


def load_normal(path):
    """Load a normal-map PNG and convert to class indices.

    Transparent pixels (alpha < 0.5) get IGNORE_INDEX (-1).

    Returns:
        normal: (H, W) int64 tensor with values in {-1, 0..8}
    """
    img = Image.open(path).convert('RGBA')
    arr = np.array(img)  # (H, W, 4) uint8
    alpha = arr[:, :, 3]
    rgb = arr[:, :, :3]

    classes = rgb_to_class_index(rgb, alpha=alpha)
    classes[alpha < 128] = IGNORE_INDEX

    return torch.from_numpy(classes).long()


def pad_to_size(tensor, target_h, target_w, fill_value=0):
    """Pad a tensor (C, H, W) or (H, W) to the target size, bottom-right."""
    if tensor.ndim == 3:
        _, h, w = tensor.shape
        pad = (0, target_w - w, 0, target_h - h)  # left, right, top, bottom
        return F.pad(tensor, pad, value=fill_value)
    else:
        h, w = tensor.shape
        pad = (0, target_w - w, 0, target_h - h)
        return F.pad(tensor, pad, value=fill_value)


def _round_up_to_4(n):
    """Round n up to the nearest multiple of 4."""
    return ((n + 3) // 4) * 4


class Facet9Dataset(Dataset):
    """PyTorch dataset of sprite / normal-map pairs.

    Args:
        sprite_dir:  Path to directory of RGBA sprite PNGs.
        normal_dir:  Path to directory of matching normal-map PNGs.
        pad_to:      Pad all images to this square size (must be divisible by 4).
        augment_fn:  Optional callable(sprite, normal) -> (sprite, normal).
    """

    def __init__(self, sprite_dir, normal_dir, pad_to=0, augment_fn=None):
        self.sprite_dir = sprite_dir
        self.normal_dir = normal_dir
        self.augment_fn = augment_fn

        # Find matching pairs by filename (any image extension)
        sprite_files = {os.path.splitext(f)[0]: f
                        for f in os.listdir(sprite_dir)
                        if f.lower().endswith(('.png', '.PNG'))}
        normal_files = {os.path.splitext(f)[0]: f
                        for f in os.listdir(normal_dir)
                        if f.lower().endswith(('.png', '.PNG'))}
        common = sorted(set(sprite_files) & set(normal_files))
        if not common:
            raise FileNotFoundError(
                f"No matching pairs found in {sprite_dir} and {normal_dir}")

        self.pairs = [
            (os.path.join(sprite_dir, sprite_files[name]),
             os.path.join(normal_dir, normal_files[name]))
            for name in common
        ]

        # Auto-detect pad_to from largest image if not specified
        if pad_to <= 0:
            max_dim = 0
            for sp, _ in self.pairs:
                img = Image.open(sp)
                max_dim = max(max_dim, img.width, img.height)
                img.close()
            pad_to = _round_up_to_4(max_dim)

        self.pad_to = pad_to
        assert self.pad_to % 4 == 0, f"pad_to must be divisible by 4, got {self.pad_to}"
        print(f"Facet9Dataset: {len(self.pairs)} pairs, pad_to={self.pad_to}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        sprite_path, normal_path = self.pairs[idx]
        sprite = load_sprite(sprite_path)   # (4, H, W) float32
        normal = load_normal(normal_path)   # (H, W)    int64

        # Optional augmentation (before padding)
        if self.augment_fn is not None:
            sprite, normal = self.augment_fn(sprite, normal)

        # Pad to fixed size
        _, h, w = sprite.shape
        if h > self.pad_to or w > self.pad_to:
            raise ValueError(
                f"{sprite_path}: size {h}x{w} exceeds pad_to={self.pad_to}")
        sprite = pad_to_size(sprite, self.pad_to, self.pad_to, fill_value=0)
        normal = pad_to_size(normal, self.pad_to, self.pad_to, fill_value=IGNORE_INDEX)

        return sprite, normal


if __name__ == '__main__':
    print("=== Dataset Module Verification ===\n")

    # Print palette
    print("9-direction normal palette:")
    for i, (r, g, b) in enumerate(PALETTE):
        print(f"  {i}: ({r:3d}, {g:3d}, {b:3d})  {DIRECTION_NAMES[i]}")
    print()

    # Round-trip test: palette -> class index -> palette
    print("Round-trip palette test:")
    test_img = np.array(PALETTE, dtype=np.uint8).reshape(1, 9, 3)
    indices = rgb_to_class_index(test_img)
    for i in range(9):
        assert indices[0, i] == i, f"Class {i} mapped to {indices[0, i]}"
    print("  All 9 palette colors map to correct class indices")

    # Test with slightly off-palette colors (noise)
    print("\nNearest-color fallback test:")
    noisy = np.array(PALETTE, dtype=np.float32)
    noisy += np.random.uniform(-15, 15, noisy.shape)
    noisy = np.clip(noisy, 0, 255).astype(np.uint8).reshape(1, 9, 3)
    indices_noisy = rgb_to_class_index(noisy)
    correct = sum(indices_noisy[0, i] == i for i in range(9))
    print(f"  {correct}/9 noisy colors matched correctly")

    # Try loading dataset if it exists
    sprite_dir = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'sprites')
    normal_dir = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'normals')
    if (os.path.isdir(sprite_dir) and os.path.isdir(normal_dir)):
        try:
            ds = Facet9Dataset(sprite_dir, normal_dir, pad_to=64)
            if len(ds) > 0:
                s, n = ds[0]
                print(f"\n  Sample sprite shape: {tuple(s.shape)}")
                print(f"  Sample normal shape: {tuple(n.shape)}")
                print(f"  Normal classes present: {torch.unique(n).tolist()}")
        except FileNotFoundError:
            print("\n  No dataset pairs found yet (expected for empty repo)")

    print("\nAll checks passed.")
