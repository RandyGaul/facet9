"""
quantize_normals.py -- Snap normal-map pixels to the exact 9-color palette.

Reads every PNG in a normals directory, replaces each opaque pixel's RGB with
the nearest palette color (from normals.png), and overwrites the file in place.
Transparent pixels are left untouched.

Usage:
    python quantize_normals.py ../dataset/normals
    python quantize_normals.py ../dataset/normals --dry-run
    python quantize_normals.py ../dataset/normals --backup
"""

import argparse
import os
import shutil
import sys

import numpy as np
from PIL import Image

# The 9-direction palette (must match dataset.py / normals.png).
PALETTE = np.array([
    [122, 122, 255],  # 0: Forward
    [118, 202, 255],  # 1: Up
    [119,  48, 255],  # 2: Down
    [ 51, 126, 255],  # 3: Left
    [200, 119, 255],  # 4: Right
    [ 47, 200, 255],  # 5: Up-Left
    [198, 200, 255],  # 6: Up-Right
    [ 47,  52, 255],  # 7: Down-Left
    [207,  47, 255],  # 8: Down-Right
], dtype=np.float32)

DIRECTION_NAMES = [
    "Forward", "Up", "Down", "Left", "Right",
    "Up-Left", "Up-Right", "Down-Left", "Down-Right",
]


def quantize_image(rgba):
    """Snap all opaque pixels to the nearest palette color.

    Args:
        rgba: (H, W, 4) uint8 numpy array

    Returns:
        quantized: (H, W, 4) uint8 numpy array (modified copy)
        stats: dict with 'total_opaque', 'already_exact', 'changed',
               'max_distance', 'class_counts'
    """
    result = rgba.copy()
    h, w = rgba.shape[:2]
    alpha = rgba[:, :, 3]
    rgb = rgba[:, :, :3].astype(np.float32)

    opaque = alpha >= 128
    n_opaque = opaque.sum()

    if n_opaque == 0:
        return result, {'total_opaque': 0, 'already_exact': 0,
                        'changed': 0, 'max_distance': 0.0,
                        'class_counts': [0] * 9}

    # Flatten opaque pixels
    flat_rgb = rgb[opaque]  # (N, 3)

    # Squared distance to each palette color
    diffs = flat_rgb[:, None, :] - PALETTE[None, :, :]  # (N, 9, 3)
    dists_sq = (diffs ** 2).sum(axis=2)                  # (N, 9)
    best_idx = dists_sq.argmin(axis=1)                    # (N,)
    min_dists = np.sqrt(dists_sq.min(axis=1))             # (N,)

    # Check how many were already exact
    already_exact = (min_dists < 0.5).sum()

    # Replace with palette colors
    new_rgb = PALETTE[best_idx].astype(np.uint8)  # (N, 3)
    result_rgb = result[:, :, :3]
    result_rgb[opaque] = new_rgb

    # Class distribution
    class_counts = [0] * 9
    for c in range(9):
        class_counts[c] = int((best_idx == c).sum())

    stats = {
        'total_opaque': int(n_opaque),
        'already_exact': int(already_exact),
        'changed': int(n_opaque - already_exact),
        'max_distance': float(min_dists.max()),
        'class_counts': class_counts,
    }
    return result, stats


def main():
    parser = argparse.ArgumentParser(
        description='Quantize normal maps to the exact 9-color palette')
    parser.add_argument('normals_dir',
                        help='Directory containing normal-map PNGs')
    parser.add_argument('--dry-run', action='store_true',
                        help='Report changes without writing files')
    parser.add_argument('--backup', action='store_true',
                        help='Save originals as .bak.png before overwriting')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Print per-file class distribution')
    args = parser.parse_args()

    if not os.path.isdir(args.normals_dir):
        print(f"Error: {args.normals_dir} is not a directory")
        return 1

    files = sorted(f for f in os.listdir(args.normals_dir)
                   if f.lower().endswith('.png'))
    if not files:
        print(f"No PNG files found in {args.normals_dir}")
        return 1

    print(f"Processing {len(files)} normal maps in {args.normals_dir}")
    if args.dry_run:
        print("(dry run -- no files will be modified)\n")
    print()

    total_changed = 0
    total_opaque = 0
    total_exact = 0
    global_class_counts = [0] * 9
    worst_distance = 0.0
    files_modified = 0

    for fname in files:
        path = os.path.join(args.normals_dir, fname)
        img = Image.open(path).convert('RGBA')
        rgba = np.array(img)

        quantized, stats = quantize_image(rgba)

        total_opaque += stats['total_opaque']
        total_exact += stats['already_exact']
        total_changed += stats['changed']
        worst_distance = max(worst_distance, stats['max_distance'])
        for c in range(9):
            global_class_counts[c] += stats['class_counts'][c]

        if stats['changed'] > 0:
            files_modified += 1
            pct = 100.0 * stats['changed'] / max(stats['total_opaque'], 1)
            print(f"  {fname}: {stats['changed']}/{stats['total_opaque']} "
                  f"pixels changed ({pct:.1f}%), "
                  f"max dist {stats['max_distance']:.1f}")

            if args.verbose:
                for c in range(9):
                    if stats['class_counts'][c] > 0:
                        print(f"    {DIRECTION_NAMES[c]:>12}: "
                              f"{stats['class_counts'][c]}")

            if not args.dry_run:
                if args.backup:
                    bak = path + '.bak.png'
                    if not os.path.exists(bak):
                        shutil.copy2(path, bak)

                out_img = Image.fromarray(quantized)
                out_img.save(path)
        else:
            if args.verbose:
                print(f"  {fname}: already quantized")

    print(f"\n--- Summary ---")
    print(f"Files:            {len(files)}")
    print(f"Files modified:   {files_modified}")
    print(f"Total opaque px:  {total_opaque:,}")
    print(f"Already exact:    {total_exact:,} "
          f"({100.0 * total_exact / max(total_opaque, 1):.1f}%)")
    print(f"Pixels changed:   {total_changed:,} "
          f"({100.0 * total_changed / max(total_opaque, 1):.1f}%)")
    print(f"Worst distance:   {worst_distance:.1f}")
    print()
    print("Global class distribution:")
    for c in range(9):
        bar = '#' * (global_class_counts[c] * 40 // max(max(global_class_counts), 1))
        print(f"  {DIRECTION_NAMES[c]:>12}: {global_class_counts[c]:>8,}  {bar}")

    if args.dry_run:
        print(f"\n(dry run -- no files were modified)")
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
