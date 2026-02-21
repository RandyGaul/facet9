"""
visualize_augment.py -- Visualize all augmentation types on dataset sprites.

Usage:
    python visualize_augment.py [--data ../dataset] [--out augment_viz.png] [--sprites 4]

Produces a grid image showing each augmentation applied to a few sample sprites.
Rows = augmentation types, Columns = sample sprites (sprite + normal side by side).
"""

import argparse
import os
import sys
import random

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dataset import (
    load_sprite, load_normal, PALETTE, DIRECTION_NAMES, IGNORE_INDEX, NUM_CLASSES,
)
from augment import (
    DIHEDRAL_TRANSFORMS,
    remap_classes,
    augment_grayscale,
    augment_brightness,
    augment_contrast,
    augment_palette_swap,
    augment_translate,
    augment_add_outline,
    augment_remove_outline,
)


# Background color for transparent pixels in the visualization
BG_COLOR = (48, 48, 48)

# Normal map color for IGNORE_INDEX pixels
IGNORE_COLOR = (48, 48, 48)


def sprite_to_image(sprite_tensor):
    """Convert (4, H, W) premultiplied RGBA float tensor to a PIL RGB image.

    Un-premultiplies alpha and composites over BG_COLOR.
    """
    s = sprite_tensor.clone().cpu()
    alpha = s[3].clamp(1e-6, 1.0)
    rgb = s[:3] / alpha  # un-premultiply
    rgb = rgb.clamp(0, 1)

    h, w = s.shape[1], s.shape[2]
    img = Image.new("RGB", (w, h), BG_COLOR)
    pixels = img.load()
    for y in range(h):
        for x in range(w):
            a = s[3, y, x].item()
            if a < 0.01:
                continue
            r = int(rgb[0, y, x].item() * 255 + 0.5)
            g = int(rgb[1, y, x].item() * 255 + 0.5)
            b = int(rgb[2, y, x].item() * 255 + 0.5)
            # Alpha blend over background
            bg = BG_COLOR
            r = int(r * a + bg[0] * (1 - a) + 0.5)
            g = int(g * a + bg[1] * (1 - a) + 0.5)
            b = int(b * a + bg[2] * (1 - a) + 0.5)
            pixels[x, y] = (min(r, 255), min(g, 255), min(b, 255))
    return img


def normal_to_image(normal_tensor):
    """Convert (H, W) class-index tensor to a PIL RGB image using the palette."""
    n = normal_tensor.cpu().numpy()
    h, w = n.shape
    img = Image.new("RGB", (w, h), IGNORE_COLOR)
    pixels = img.load()
    for y in range(h):
        for x in range(w):
            c = n[y, x]
            if 0 <= c < NUM_CLASSES:
                pixels[x, y] = PALETTE[c]
    return img


def scale_image(img, factor):
    """Nearest-neighbor upscale by integer factor."""
    return img.resize((img.width * factor, img.height * factor), Image.NEAREST)


# Each augmentation: (label, function(sprite, normal) -> (sprite, normal))
# For color-only augmentations, normals pass through unchanged.
def make_augmentation_list():
    """Build the list of (name, aug_fn) pairs to visualize."""
    augs = []

    # Original (no augmentation)
    augs.append(("original", lambda s, n: (s, n)))

    # Dihedral transforms
    for name, img_fn, remap in DIHEDRAL_TRANSFORMS:
        if name == "identity":
            continue

        def make_dihedral(fn, rm):
            def aug(s, n):
                s2 = fn(s)
                n2 = remap_classes(fn(n.unsqueeze(0)).squeeze(0), rm)
                return s2, n2
            return aug

        augs.append((name, make_dihedral(img_fn, remap)))

    # Color augmentations (forced -- prob=1.0)
    augs.append(("grayscale", lambda s, n: (augment_grayscale(s, prob=1.0), n)))
    augs.append(("brightness", lambda s, n: (augment_brightness(s, prob=1.0, range_=(0.6, 0.6)), n)))
    augs.append(("contrast", lambda s, n: (augment_contrast(s, prob=1.0, range_=(1.5, 1.5)), n)))
    augs.append(("palette_swap", lambda s, n: (augment_palette_swap(s, prob=1.0), n)))

    # Spatial
    augs.append(("translate", lambda s, n: augment_translate(s, n, max_shift=4)))

    # Style
    augs.append(("add_outline", lambda s, n: augment_add_outline(s, n, prob=1.0)))
    augs.append(("remove_outline", lambda s, n: augment_remove_outline(s, n, prob=1.0)))

    return augs


def find_sample_sprites(sprite_dir, normal_dir, count=4):
    """Pick a diverse set of sample sprites from the dataset."""
    sprite_files = {os.path.splitext(f)[0]: f
                    for f in os.listdir(sprite_dir)
                    if f.lower().endswith('.png')}
    normal_files = {os.path.splitext(f)[0]: f
                    for f in os.listdir(normal_dir)
                    if f.lower().endswith('.png')}
    common = sorted(set(sprite_files) & set(normal_files))

    # Pick sprites with diverse sizes -- sort by pixel count, sample evenly
    sizes = []
    for name in common:
        sp = os.path.join(sprite_dir, sprite_files[name])
        im = Image.open(sp)
        sizes.append((im.width * im.height, name))
        im.close()
    sizes.sort()

    # Evenly spaced samples
    if len(sizes) <= count:
        selected = [name for _, name in sizes]
    else:
        step = len(sizes) / count
        selected = [sizes[int(i * step)][1] for i in range(count)]

    pairs = []
    for name in selected:
        sp = os.path.join(sprite_dir, sprite_files[name])
        nm = os.path.join(normal_dir, normal_files[name])
        pairs.append((name, sp, nm))

    return pairs


def main():
    parser = argparse.ArgumentParser(description="Visualize augmentations")
    parser.add_argument("--data", default="../dataset",
                        help="Path to dataset root")
    parser.add_argument("--out", default="augment_viz.png",
                        help="Output image path")
    parser.add_argument("--sprites", type=int, default=4,
                        help="Number of sample sprites to show")
    parser.add_argument("--scale", type=int, default=3,
                        help="Upscale factor for pixel art")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    sprite_dir = os.path.join(args.data, "sprites")
    normal_dir = os.path.join(args.data, "normals")

    samples = find_sample_sprites(sprite_dir, normal_dir, args.sprites)
    augmentations = make_augmentation_list()

    print(f"Samples: {[name for name, _, _ in samples]}")
    print(f"Augmentations: {[name for name, _ in augmentations]}")
    print()

    # Load all sample pairs
    loaded = []
    for name, sp, nm in samples:
        sprite = load_sprite(sp)
        normal = load_normal(nm)
        loaded.append((name, sprite, normal))

    # Render each cell: for each augmentation x each sample, produce
    # a sprite image and a normal image side by side.
    cell_images = []  # [row][col] = PIL image
    row_labels = []
    col_labels = []
    scale = args.scale

    for name, _, _ in loaded:
        col_labels.append(name)

    for aug_name, aug_fn in augmentations:
        row_labels.append(aug_name)
        row = []
        for _, sprite, normal in loaded:
            s_aug, n_aug = aug_fn(sprite.clone(), normal.clone())
            s_img = scale_image(sprite_to_image(s_aug), scale)
            n_img = scale_image(normal_to_image(n_aug), scale)

            # Side by side with a 2px gap
            gap = 2
            pair = Image.new("RGB", (s_img.width + gap + n_img.width, max(s_img.height, n_img.height)), BG_COLOR)
            pair.paste(s_img, (0, 0))
            pair.paste(n_img, (s_img.width + gap, 0))
            row.append(pair)
        cell_images.append(row)

    # Compute layout: find max cell size per column and per row
    n_rows = len(cell_images)
    n_cols = len(cell_images[0])

    col_widths = [0] * n_cols
    row_heights = [0] * n_rows
    for r in range(n_rows):
        for c in range(n_cols):
            img = cell_images[r][c]
            col_widths[c] = max(col_widths[c], img.width)
            row_heights[r] = max(row_heights[r], img.height)

    # Assemble final image
    label_width = 140
    label_height = 16
    padding = 6

    total_w = label_width + sum(w + padding for w in col_widths)
    total_h = label_height + sum(h + padding for h in row_heights)

    canvas = Image.new("RGB", (total_w, total_h), (32, 32, 32))
    draw = ImageDraw.Draw(canvas)

    # Try to load a font, fall back to default
    try:
        font = ImageFont.truetype("arial.ttf", 12)
    except (OSError, IOError):
        font = ImageFont.load_default()

    # Column headers
    x = label_width
    for c in range(n_cols):
        draw.text((x + 4, 1), col_labels[c], fill=(200, 200, 200), font=font)
        x += col_widths[c] + padding

    # Row labels and cells
    y = label_height
    for r in range(n_rows):
        # Row label
        draw.text((4, y + 4), row_labels[r], fill=(200, 200, 200), font=font)

        x = label_width
        for c in range(n_cols):
            canvas.paste(cell_images[r][c], (x, y))
            x += col_widths[c] + padding
        y += row_heights[r] + padding

    canvas.save(args.out)
    print(f"Saved {canvas.width}x{canvas.height} visualization to {args.out}")


if __name__ == "__main__":
    main()
