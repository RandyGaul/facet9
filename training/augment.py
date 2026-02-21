"""
augment.py -- Augmentation pipeline with normal-direction remapping.

Geometric transforms (dihedral group D4, 8 elements) require remapping the
per-pixel normal class indices so that the normal directions stay physically
correct after the spatial transform.

The 9 normal directions on a 3x3 grid:
    5(UL)  1(U)   6(UR)
    3(L)   0(F)   4(R)
    7(DL)  2(D)   8(DR)

2D normal-vector components (ignoring Z):
    0 F:  ( 0, 0)     1 U:  ( 0, 1)     2 D:  ( 0,-1)
    3 L:  (-1, 0)     4 R:  ( 1, 0)     5 UL: (-1, 1)
    6 UR: ( 1, 1)     7 DL: (-1,-1)     8 DR: ( 1,-1)
"""

import random
import torch
import torch.nn.functional as F
import numpy as np

IGNORE_INDEX = -1
NUM_CLASSES = 9

# -----------------------------------------------------------------------
# Dihedral group remap tables
#
# remap[i] = the new class index for original class i after the transform.
#
# Derivation: each geometric transform applies (x,y) -> (x',y') to the
# 2D normal vector.  We look up which direction the result matches.
#
#   identity      : (x,y) -> ( x,  y)
#   hflip         : (x,y) -> (-x,  y)
#   vflip         : (x,y) -> ( x, -y)
#   rot90_ccw     : (x,y) -> (-y,  x)
#   rot180        : (x,y) -> (-x, -y)
#   rot270_ccw    : (x,y) -> ( y, -x)
#   rot90_hflip   : (x,y) -> ( y,  x)  [rot90_ccw then hflip]
#   rot270_hflip  : (x,y) -> (-y, -x)  [rot270_ccw then hflip]
# -----------------------------------------------------------------------

REMAP_IDENTITY     = [0, 1, 2, 3, 4, 5, 6, 7, 8]
REMAP_HFLIP        = [0, 1, 2, 4, 3, 6, 5, 8, 7]
REMAP_VFLIP        = [0, 2, 1, 3, 4, 7, 8, 5, 6]
REMAP_ROT90_CCW    = [0, 3, 4, 2, 1, 7, 5, 8, 6]
REMAP_ROT180       = [0, 2, 1, 4, 3, 8, 7, 6, 5]
REMAP_ROT270_CCW   = [0, 4, 3, 1, 2, 6, 8, 5, 7]
REMAP_ROT90_HFLIP  = [0, 4, 3, 2, 1, 8, 6, 7, 5]
REMAP_ROT270_HFLIP = [0, 3, 4, 1, 2, 5, 7, 6, 8]

# Each entry: (name, image_transform_fn, remap_table)
DIHEDRAL_TRANSFORMS = [
    ("identity",
     lambda img: img,
     REMAP_IDENTITY),
    ("hflip",
     lambda img: torch.flip(img, [-1]),
     REMAP_HFLIP),
    ("vflip",
     lambda img: torch.flip(img, [-2]),
     REMAP_VFLIP),
    ("rot90_ccw",
     lambda img: torch.rot90(img, 1, [-2, -1]),
     REMAP_ROT90_CCW),
    ("rot180",
     lambda img: torch.rot90(img, 2, [-2, -1]),
     REMAP_ROT180),
    ("rot270_ccw",
     lambda img: torch.rot90(img, 3, [-2, -1]),
     REMAP_ROT270_CCW),
    ("rot90_hflip",
     lambda img: torch.flip(torch.rot90(img, 1, [-2, -1]), [-1]),
     REMAP_ROT90_HFLIP),
    ("rot270_hflip",
     lambda img: torch.flip(torch.rot90(img, 3, [-2, -1]), [-1]),
     REMAP_ROT270_HFLIP),
]


def remap_classes(normal_map, remap_table):
    """Remap class indices according to a permutation table.

    Preserves IGNORE_INDEX (-1) for transparent pixels.

    Args:
        normal_map: (H, W) int64 tensor, values in {-1, 0..8}
        remap_table: list of 9 ints, remap_table[old] = new

    Returns:
        (H, W) int64 tensor with remapped classes
    """
    lut = torch.tensor(remap_table, dtype=torch.long, device=normal_map.device)
    mask = normal_map >= 0
    result = torch.full_like(normal_map, IGNORE_INDEX)
    result[mask] = lut[normal_map[mask]]
    return result


# -----------------------------------------------------------------------
# Color augmentations (sprite only, normals unchanged)
# -----------------------------------------------------------------------

def augment_grayscale(sprite, prob=0.2):
    """Convert RGB channels to grayscale with some probability.
    Preserves alpha channel."""
    if random.random() > prob:
        return sprite
    r, g, b, a = sprite[0], sprite[1], sprite[2], sprite[3]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return torch.stack([gray, gray, gray, a])


def augment_brightness(sprite, prob=0.3, range_=(0.7, 1.3)):
    """Random brightness jitter on RGB channels. Preserves alpha."""
    if random.random() > prob:
        return sprite
    factor = random.uniform(*range_)
    out = sprite.clone()
    out[:3] = (out[:3] * factor).clamp(0, 1)
    return out


def augment_contrast(sprite, prob=0.3, range_=(0.7, 1.3)):
    """Random contrast jitter around mean RGB. Preserves alpha."""
    if random.random() > prob:
        return sprite
    factor = random.uniform(*range_)
    rgb = sprite[:3]
    mask = sprite[3] > 0.5
    if not mask.any():
        return sprite
    mean = rgb[:, mask].mean()
    out = sprite.clone()
    out[:3] = ((rgb - mean) * factor + mean).clamp(0, 1)
    return out


def augment_palette_swap(sprite, prob=0.3):
    """Randomly permute the color palette while preserving luminance order.

    Finds unique opaque colors, sorts by luminance, generates a new random
    palette sorted the same way, and swaps.
    """
    if random.random() > prob:
        return sprite
    alpha = sprite[3]
    mask = alpha > 0.5
    if not mask.any():
        return sprite

    rgb = sprite[:3, mask]  # (3, N)
    lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]

    # Quantize to find unique colors
    rgb_quant = (rgb * 255).round().long()
    keys = rgb_quant[0] * 65536 + rgb_quant[1] * 256 + rgb_quant[2]
    unique_keys = torch.unique(keys)

    if len(unique_keys) < 2:
        return sprite

    # Original palette sorted by luminance
    orig_colors = []
    for k in unique_keys:
        r = (k // 65536).item()
        g = ((k % 65536) // 256).item()
        b = (k % 256).item()
        l = 0.299 * r + 0.587 * g + 0.114 * b
        orig_colors.append((l, r, g, b, k.item()))
    orig_colors.sort(key=lambda x: x[0])

    # Generate random replacement colors, then sort by luminance
    new_colors = []
    for _ in range(len(orig_colors)):
        nr, ng, nb = random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)
        nl = 0.299 * nr + 0.587 * ng + 0.114 * nb
        new_colors.append((nl, nr, ng, nb))
    new_colors.sort(key=lambda x: x[0])

    # Build replacement map
    out = sprite.clone()
    full_rgb = (sprite[:3] * 255).round().long()
    full_keys = full_rgb[0] * 65536 + full_rgb[1] * 256 + full_rgb[2]

    for i, (_, _, _, _, ok) in enumerate(orig_colors):
        _, nr, ng, nb = new_colors[i]
        kmask = (full_keys == ok) & mask
        if kmask.any():
            out[0, kmask] = nr / 255.0
            out[1, kmask] = ng / 255.0
            out[2, kmask] = nb / 255.0

    return out


def apply_color_augmentations(sprite):
    """Chain all color augmentations."""
    sprite = augment_grayscale(sprite)
    sprite = augment_palette_swap(sprite)
    sprite = augment_brightness(sprite)
    sprite = augment_contrast(sprite)
    return sprite


# -----------------------------------------------------------------------
# Spatial augmentation
# -----------------------------------------------------------------------

def augment_translate(sprite, normal, max_shift=4):
    """Random translation with transparent fill."""
    if max_shift <= 0:
        return sprite, normal
    _, h, w = sprite.shape
    dx = random.randint(-max_shift, max_shift)
    dy = random.randint(-max_shift, max_shift)
    if dx == 0 and dy == 0:
        return sprite, normal

    new_sprite = torch.zeros_like(sprite)
    new_normal = torch.full_like(normal, IGNORE_INDEX)

    # Source and destination slices
    sy = slice(max(0, -dy), min(h, h - dy))
    sx = slice(max(0, -dx), min(w, w - dx))
    dy_s = slice(max(0, dy), min(h, h + dy))
    dx_s = slice(max(0, dx), min(w, w + dx))

    new_sprite[:, dy_s, dx_s] = sprite[:, sy, sx]
    new_normal[dy_s, dx_s] = normal[sy, sx]
    return new_sprite, new_normal


# -----------------------------------------------------------------------
# Style augmentations (outline add/remove)
# -----------------------------------------------------------------------

def _get_opaque_mask(sprite):
    """Return (H, W) bool mask of opaque pixels."""
    return sprite[3] > 0.5


def _dilate_mask(mask, iterations=1):
    """Dilate a 2D boolean mask by 1 pixel using 3x3 max-pooling."""
    m = mask.float().unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    for _ in range(iterations):
        m = F.max_pool2d(m, 3, stride=1, padding=1)
    return m.squeeze() > 0.5


def _nearest_interior_normal(outline_mask, interior_mask, normal_map):
    """For each outline pixel, copy the normal of the nearest interior pixel.

    Simple approach: check 8 neighbours, pick the first interior one found.
    """
    result = torch.full_like(normal_map, IGNORE_INDEX)
    h, w = normal_map.shape
    oy, ox = torch.where(outline_mask)
    for i in range(len(oy)):
        y, x = oy[i].item(), ox[i].item()
        best = IGNORE_INDEX
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and interior_mask[ny, nx]:
                    best = normal_map[ny, nx].item()
                    break
            if best != IGNORE_INDEX:
                break
        result[y, x] = best
    return result


def augment_add_outline(sprite, normal, prob=0.3):
    """Add a 1-pixel outline around the sprite.

    Outline pixels get black, white, or dark color (random).
    Their normal is copied from the nearest interior pixel.
    """
    if random.random() > prob:
        return sprite, normal

    opaque = _get_opaque_mask(sprite)
    if not opaque.any():
        return sprite, normal

    dilated = _dilate_mask(opaque)
    outline = dilated & ~opaque

    if not outline.any():
        return sprite, normal

    # Choose outline color
    choice = random.choice(['black', 'white', 'dark'])
    if choice == 'black':
        color = torch.tensor([0.0, 0.0, 0.0], device=sprite.device)
    elif choice == 'white':
        color = torch.tensor([1.0, 1.0, 1.0], device=sprite.device)
    else:
        v = random.uniform(0.05, 0.25)
        color = torch.tensor([v, v, v], device=sprite.device)

    # Copy normals from nearest interior pixel
    outline_normals = _nearest_interior_normal(outline, opaque, normal)

    out_sprite = sprite.clone()
    out_normal = normal.clone()
    for c in range(3):
        out_sprite[c][outline] = color[c]
    out_sprite[3][outline] = 1.0  # fully opaque
    out_normal[outline] = outline_normals[outline]

    return out_sprite, out_normal


def augment_remove_outline(sprite, normal, prob=0.3):
    """Remove single-pixel-thick border that is darker or lighter than interior.

    Detects border pixels adjacent to transparency, checks if they're
    significantly different in luminance from their interior neighbours,
    and removes them.
    """
    if random.random() > prob:
        return sprite, normal

    opaque = _get_opaque_mask(sprite)
    if not opaque.any():
        return sprite, normal

    # Find border pixels: opaque pixels adjacent to at least one transparent pixel
    transparent = ~opaque
    dilated_transparent = _dilate_mask(transparent)
    border = opaque & dilated_transparent

    if not border.any():
        return sprite, normal

    # Compute luminance
    lum = 0.299 * sprite[0] + 0.587 * sprite[1] + 0.114 * sprite[2]

    # For each border pixel, compare to average luminance of opaque non-border neighbours
    interior = opaque & ~border
    h, w = lum.shape
    by, bx = torch.where(border)
    remove = torch.zeros_like(border)

    for i in range(len(by)):
        y, x = by[i].item(), bx[i].item()
        neighbor_lums = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and interior[ny, nx]:
                    neighbor_lums.append(lum[ny, nx].item())

        if len(neighbor_lums) == 0:
            continue
        avg_lum = sum(neighbor_lums) / len(neighbor_lums)
        pixel_lum = lum[y, x].item()
        # Remove if significantly darker or lighter
        if abs(pixel_lum - avg_lum) > 0.3:
            remove[y, x] = True

    if not remove.any():
        return sprite, normal

    out_sprite = sprite.clone()
    out_normal = normal.clone()
    out_sprite[:, remove] = 0.0   # transparent
    out_normal[remove] = IGNORE_INDEX
    return out_sprite, out_normal


# -----------------------------------------------------------------------
# Combined augmentation pipeline
# -----------------------------------------------------------------------

def augment(sprite, normal):
    """Apply the full augmentation pipeline to a sprite/normal pair.

    Args:
        sprite: (4, H, W) float32, premultiplied RGBA
        normal: (H, W) int64, class indices or -1

    Returns:
        augmented (sprite, normal)
    """
    # 1) Random dihedral transform
    _, img_fn, remap = random.choice(DIHEDRAL_TRANSFORMS)
    sprite = img_fn(sprite)
    normal = remap_classes(img_fn(normal.unsqueeze(0)).squeeze(0), remap)

    # 2) Color augmentations (sprite only)
    sprite = apply_color_augmentations(sprite)

    # 3) Style augmentations
    sprite, normal = augment_add_outline(sprite, normal, prob=0.15)
    sprite, normal = augment_remove_outline(sprite, normal, prob=0.15)

    # 4) Spatial
    sprite, normal = augment_translate(sprite, normal, max_shift=3)

    return sprite, normal


# -----------------------------------------------------------------------
# Mathematical verification of remap tables
# -----------------------------------------------------------------------

def _compose(a, b):
    """Compose two remap tables: result[i] = b[a[i]]."""
    return [b[a[i]] for i in range(len(a))]


def _is_identity(t):
    return t == list(range(len(t)))


def verify_remap_tables():
    """Mathematically verify all remap tables for correctness.

    Checks group-theoretic identities that MUST hold for the dihedral group D4.
    """
    print("Verifying remap tables against dihedral group identities...\n")
    ok = True

    # 1) rot90^4 = identity
    r = REMAP_ROT90_CCW
    r2 = _compose(r, r)
    r3 = _compose(r2, r)
    r4 = _compose(r3, r)
    if not _is_identity(r4):
        print("  FAIL: rot90^4 != identity")
        ok = False
    else:
        print("  rot90^4 = identity")

    # 2) rot90^2 = rot180
    if r2 != REMAP_ROT180:
        print(f"  FAIL: rot90^2 = {r2} != rot180 = {REMAP_ROT180}")
        ok = False
    else:
        print("  rot90^2 = rot180")

    # 3) rot90^3 = rot270
    if r3 != REMAP_ROT270_CCW:
        print(f"  FAIL: rot90^3 = {r3} != rot270 = {REMAP_ROT270_CCW}")
        ok = False
    else:
        print("  rot90^3 = rot270")

    # 4) hflip^2 = identity
    hh = _compose(REMAP_HFLIP, REMAP_HFLIP)
    if not _is_identity(hh):
        print("  FAIL: hflip^2 != identity")
        ok = False
    else:
        print("  hflip^2 = identity")

    # 5) vflip^2 = identity
    vv = _compose(REMAP_VFLIP, REMAP_VFLIP)
    if not _is_identity(vv):
        print("  FAIL: vflip^2 != identity")
        ok = False
    else:
        print("  vflip^2 = identity")

    # 6) hflip . vflip = rot180
    hv = _compose(REMAP_HFLIP, REMAP_VFLIP)
    if hv != REMAP_ROT180:
        print(f"  FAIL: hflip.vflip = {hv} != rot180")
        ok = False
    else:
        print("  hflip . vflip = rot180")

    # 7) vflip . hflip = rot180
    vh = _compose(REMAP_VFLIP, REMAP_HFLIP)
    if vh != REMAP_ROT180:
        print(f"  FAIL: vflip.hflip = {vh} != rot180")
        ok = False
    else:
        print("  vflip . hflip = rot180")

    # 8) (rot90 . hflip)^2 = identity  (reflection has order 2)
    rh = _compose(REMAP_ROT90_CCW, REMAP_HFLIP)
    if rh != REMAP_ROT90_HFLIP:
        print(f"  FAIL: rot90.hflip table mismatch: {rh} != {REMAP_ROT90_HFLIP}")
        ok = False
    else:
        print("  rot90 . hflip matches REMAP_ROT90_HFLIP")

    rh2 = _compose(REMAP_ROT90_HFLIP, REMAP_ROT90_HFLIP)
    if not _is_identity(rh2):
        print("  FAIL: (rot90_hflip)^2 != identity")
        ok = False
    else:
        print("  (rot90_hflip)^2 = identity")

    # 9) (rot270 . hflip)^2 = identity
    r3h = _compose(REMAP_ROT270_CCW, REMAP_HFLIP)
    if r3h != REMAP_ROT270_HFLIP:
        print(f"  FAIL: rot270.hflip table mismatch: {r3h} != {REMAP_ROT270_HFLIP}")
        ok = False
    else:
        print("  rot270 . hflip matches REMAP_ROT270_HFLIP")

    r3h2 = _compose(REMAP_ROT270_HFLIP, REMAP_ROT270_HFLIP)
    if not _is_identity(r3h2):
        print("  FAIL: (rot270_hflip)^2 != identity")
        ok = False
    else:
        print("  (rot270_hflip)^2 = identity")

    # 10) Verify against actual 2D vector math
    print("\n  Verifying remap tables against 2D vector transforms...")
    vecs = {
        0: ( 0,  0), 1: ( 0,  1), 2: ( 0, -1),
        3: (-1,  0), 4: ( 1,  0), 5: (-1,  1),
        6: ( 1,  1), 7: (-1, -1), 8: ( 1, -1),
    }
    vec_to_idx = {v: k for k, v in vecs.items()}

    transforms_2d = {
        "identity":      lambda x, y: ( x,  y),
        "hflip":         lambda x, y: (-x,  y),
        "vflip":         lambda x, y: ( x, -y),
        "rot90_ccw":     lambda x, y: (-y,  x),
        "rot180":        lambda x, y: (-x, -y),
        "rot270_ccw":    lambda x, y: ( y, -x),
        "rot90_hflip":   lambda x, y: ( y,  x),
        "rot270_hflip":  lambda x, y: (-y, -x),
    }
    remap_tables = {
        "identity":      REMAP_IDENTITY,
        "hflip":         REMAP_HFLIP,
        "vflip":         REMAP_VFLIP,
        "rot90_ccw":     REMAP_ROT90_CCW,
        "rot180":        REMAP_ROT180,
        "rot270_ccw":    REMAP_ROT270_CCW,
        "rot90_hflip":   REMAP_ROT90_HFLIP,
        "rot270_hflip":  REMAP_ROT270_HFLIP,
    }

    for name, fn in transforms_2d.items():
        table = remap_tables[name]
        for old_idx in range(9):
            x, y = vecs[old_idx]
            nx, ny = fn(x, y)
            if (nx, ny) == (0, 0):
                expected = 0
            else:
                expected = vec_to_idx.get((nx, ny))
                if expected is None:
                    print(f"    FAIL: {name} maps ({x},{y}) -> ({nx},{ny}) which is not a direction")
                    ok = False
                    continue
            if table[old_idx] != expected:
                print(f"    FAIL: {name}[{old_idx}] = {table[old_idx]} but vector math says {expected}")
                ok = False
        if ok:
            pass  # don't spam on success, summary below

    if ok:
        print("  All 8 transforms x 9 directions match vector math")

    print()
    if ok:
        print("ALL REMAP VERIFICATIONS PASSED")
    else:
        print("SOME VERIFICATIONS FAILED")
    return ok


if __name__ == '__main__':
    verify_remap_tables()

    # Quick functional test
    print("\n--- Functional augmentation test ---")
    sprite = torch.rand(4, 16, 16)
    sprite[3] = (torch.rand(16, 16) > 0.3).float()  # random alpha
    sprite[:3] *= sprite[3:]  # premultiply

    normal = torch.randint(0, 9, (16, 16)).long()
    normal[sprite[3] < 0.5] = IGNORE_INDEX

    for name, img_fn, remap in DIHEDRAL_TRANSFORMS:
        s2 = img_fn(sprite)
        n2 = remap_classes(img_fn(normal.unsqueeze(0)).squeeze(0), remap)
        assert s2.shape == sprite.shape, f"{name}: bad sprite shape"
        assert n2.shape == normal.shape, f"{name}: bad normal shape"
        # Verify ignore pixels preserved
        alpha_mask = s2[3] < 0.5
        assert (n2[alpha_mask] == IGNORE_INDEX).all(), f"{name}: lost ignore pixels"
        print(f"  {name:16s}: OK")

    # Test full pipeline
    s_aug, n_aug = augment(sprite, normal)
    print(f"\n  Full pipeline: {tuple(sprite.shape)} -> {tuple(s_aug.shape)}")
    print(f"  Normal classes: {torch.unique(n_aug).tolist()}")
    print("\nAll checks passed.")
