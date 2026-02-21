# facet9

Normal map generator for pixel art sprites.

A small U-Net (~473K params) classifies each pixel into one of 9 discrete normal directions. Drop in your pixel art sprite, get back a normal map for dynamic lighting. Intended to give an artist a strong initial normal-map, to be cleaned up manually for production, saving5 95% of the busy work involved in producing normal maps for sprites. This is still at proof-of-concept stage, as an open source and high quality training dataset is very challenging to put together.

```
Input: RGBA sprite (8x8 to 256x256)
Output: 9-direction normal map
```

## The 9 directions

```
 UL   U   UR        ( 47,200,255)  (118,202,255)  (198,200,255)
  L   F    R        ( 51,126,255)  (122,122,255)  (200,119,255)
 DL   D   DR        ( 47, 52,255)  (119, 48,255)  (207, 47,255)
```

The model outputs class indices, not fixed colors. You can swap the palette to adjust normal angles.

## How to Use

```c
#define FACET9_IMPLEMENTATION
#include "facet9.h"

// rgba_in:  premultiplied RGBA, width*height*4 bytes
// rgb_out:  normal map RGB, width*height*3 bytes
// width and height must be divisible by 4
facet9_generate(rgba_in, width, height, rgb_out);
```

That's it. Single header, no dependencies, runs on CPU.

### CLI tool

N/A (todo)

```
facet9 player1.png player1_normal.png
```

### Visualizer tool

N/A (todo)

```
cd /tools && ./visualize.exe
```

## Contributing

N/A (todo)

See [CONTRIBUTING.md](CONTRIBUTING.md) for the detailed labeling guide.

## Training

N/A (todo)

```
python training/train.py --data dataset --epochs 1000 --batch-size 16 --loss direction --pad-to 0 --out-dir training/checkpoints
```

## Convert to C

N/A (todo)

```
cd training && python export_c.py checkpoints/best.pt ../tools/facet9.h
```

## License

N/A (todo)
