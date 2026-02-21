# Contributing to facet9

The most impactful contribution is **labeled training data**: pairs of pixel art sprites and their corresponding normal maps.

## The 9-direction normal palette

Each pixel in a normal map must use exactly one of these 9 colors:

```
Direction    RGB             When to use
---------    ---             -----------
Forward      (122,122,255)   Flat surfaces facing the viewer
Up           (118,202,255)   Top of heads, tops of ledges, upper surfaces
Down         (119, 48,255)   Undersides, chins, bottom edges
Left         ( 51,126,255)   Left-facing sides of objects
Right        (200,119,255)   Right-facing sides of objects
Up-Left      ( 47,200,255)   Upper-left bevels, top-left corners
Up-Right     (198,200,255)   Upper-right bevels, top-right corners
Down-Left    ( 47, 52,255)   Lower-left bevels, bottom-left corners
Down-Right   (207, 47,255)   Lower-right bevels, bottom-right corners
```

Layout on a 3x3 grid (imagine looking at a bump from the front):

```
  UL    U    UR
   L    F     R
  DL    D    DR
```

## Labeling rules

### General approach

1. Imagine the sprite is a 3D object lit from the front
2. For each opaque pixel, ask: "which direction does this surface face?"
3. Paint that pixel with the corresponding palette color

### Common cases

- **Flat sprites** (floor tiles, UI elements): almost all Forward
- **Round objects** (heads, balls): Forward in center, cardinal directions on edges, diagonals in corners
- **Top-down views**: mostly Forward with Up/Down on vertical edges
- **Side views**: Forward for front-facing, Left/Right for sides

### Ambiguous cases

- When a pixel could be two directions, pick the one that looks best under rotating light
- Outlines/borders: match the direction of the interior pixel they border
- Single-pixel details: Forward is usually safest
- Anti-aliased edges: match the dominant surface direction, not the blended color

### What NOT to do

- Don't use colors outside the 9-color palette
- Don't leave opaque pixels unlabeled
- Don't obsess over single pixels -- the model learns patterns, not memorized maps

## File format

- **Sprites**: RGBA PNG, any size from 8x8 to 256x256, dimensions divisible by 4
- **Normals**: RGBA PNG, same dimensions as the matching sprite
- Transparent pixels in the normal map should match transparent pixels in the sprite
- File names must match between `sprites/` and `normals/` directories

## Submitting

1. Fork the repo
2. Add your sprite to `dataset/sprites/your_sprite_name.png`
3. Add the matching normal map to `dataset/normals/your_sprite_name.png`
4. Submit a PR

CI will automatically retrain the model and verify that your contribution helps (or at least doesn't hurt) model quality.

### Naming convention

Use descriptive lowercase names with underscores: `knight_idle.png`, `tree_oak.png`, `sword_iron.png`.

## Golden test set

`dataset/golden_test/` contains curated test images that are **never trained on**. These are used to measure model quality. Don't add to the golden test set without discussion.

## Dataset license

TODO
