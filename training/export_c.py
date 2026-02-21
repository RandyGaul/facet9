"""
export_c.py -- Export trained TinyUNet weights to a single-header C library.

Key optimisation: Conv2d + BatchNorm pairs are fused into a single convolution
with bias at export time.  This eliminates all batchnorm operations from the
generated C code.

    fused_weight = weight * (gamma / sqrt(running_var + eps))
    fused_bias   = beta - running_mean * (gamma / sqrt(running_var + eps))

Usage:
    python export_c.py checkpoints/best.pt ../tools/facet9.h
"""

import argparse
import os
import sys
import textwrap

import torch
import numpy as np

# Ensure training modules are importable
sys.path.insert(0, os.path.dirname(__file__))
from model import TinyUNet
from dataset import PALETTE


def fuse_conv_bn(conv, bn):
    """Fuse a Conv2d (no bias) with a following BatchNorm2d.

    Returns:
        (fused_weight, fused_bias) as numpy float32 arrays.
    """
    assert not conv.bias, "Conv should have bias=False when followed by BN"

    weight = conv.weight.data.clone()          # (out, in, kH, kW)
    gamma = bn.weight.data.clone()             # (out,)
    beta = bn.bias.data.clone()                # (out,)
    mean = bn.running_mean.data.clone()        # (out,)
    var = bn.running_var.data.clone()          # (out,)
    eps = bn.eps

    scale = gamma / torch.sqrt(var + eps)      # (out,)

    # Fuse into conv weights and bias
    fused_weight = weight * scale.reshape(-1, 1, 1, 1)
    fused_bias = beta - mean * scale

    return fused_weight.numpy(), fused_bias.numpy()


def emit_float_array(f, name, data, cols=8):
    """Write a float32 array as a C static const."""
    flat = data.flatten()
    f.write(f"static const float {name}[{len(flat)}] = {{\n")
    for i in range(0, len(flat), cols):
        chunk = flat[i:i+cols]
        vals = ', '.join(f'{v:.8e}f' for v in chunk)
        comma = ',' if i + cols < len(flat) else ''
        f.write(f"    {vals}{comma}\n")
    f.write("};\n\n")


def export_header(model, output_path):
    """Generate the complete facet9.h single-header C library."""
    model.eval()

    # Fuse all conv+bn pairs
    layers = {}
    block_names = ['enc1', 'enc2', 'enc3', 'dec2', 'dec1']
    for bname in block_names:
        block = getattr(model, bname)
        w1, b1 = fuse_conv_bn(block.conv1, block.bn1)
        w2, b2 = fuse_conv_bn(block.conv2, block.bn2)
        layers[f'{bname}_conv1'] = (w1, b1)
        layers[f'{bname}_conv2'] = (w2, b2)

    # Output conv (no BN, has bias)
    out_w = model.out_conv.weight.data.numpy()
    out_b = model.out_conv.bias.data.numpy()
    layers['out_conv'] = (out_w, out_b)

    # Verify fused inference matches original on a test input
    _verify_fusion(model, layers)

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'w') as f:
        _write_header(f, layers)

    total_floats = sum(w.size + b.size for w, b in layers.values())
    print(f"Exported {len(layers)} layers, {total_floats:,} floats "
          f"({total_floats * 4 / 1024:.1f} KB) to {output_path}")


def _verify_fusion(model, layers):
    """Verify that fused weights reproduce the original model's output."""
    model.eval()
    torch.manual_seed(123)
    x = torch.randn(1, 4, 32, 32)

    with torch.no_grad():
        expected = model(x)

    F = torch.nn.functional

    def conv(x, w, b):
        w_t = torch.from_numpy(w)
        b_t = torch.from_numpy(b)
        k = w_t.shape[2]
        return F.conv2d(x, w_t, b_t, padding=k // 2)

    def conv_block(x, name):
        """Replicate ConvBlock: two 3x3 conv+relu."""
        out = F.relu(conv(x, *layers[f'{name}_conv1']))
        out = F.relu(conv(out, *layers[f'{name}_conv2']))
        return out

    with torch.no_grad():
        # Encoder
        e1 = conv_block(x, 'enc1')
        e2 = conv_block(F.max_pool2d(e1, 2), 'enc2')
        e3 = conv_block(F.max_pool2d(e2, 2), 'enc3')

        # Decoder
        d2 = conv_block(torch.cat([F.interpolate(e3, scale_factor=2, mode='nearest'), e2], dim=1), 'dec2')
        d1 = conv_block(torch.cat([F.interpolate(d2, scale_factor=2, mode='nearest'), e1], dim=1), 'dec1')

        actual = conv(d1, *layers['out_conv'])

    max_err = (expected - actual).abs().max().item()
    if max_err > 1e-4:
        print(f"WARNING: fusion verification max error = {max_err:.6e}")
    else:
        print(f"Fusion verification passed (max error = {max_err:.6e})")


def _write_header(f, layers):
    """Write the complete facet9.h file."""
    f.write(textwrap.dedent("""\
    /*
     * facet9.h -- ML-powered normal map generator for pixel art sprites.
     *
     * GENERATED FILE -- do not edit by hand.
     * Regenerate with: python export_c.py checkpoints/best.pt ../tools/facet9.h
     *
     * Usage:
     *   #define FACET9_IMPLEMENTATION
     *   #include "facet9.h"
     *
     *   unsigned char rgba[W*H*4];  // input sprite, premultiplied RGBA
     *   unsigned char rgb[W*H*3];   // output normal map
     *   facet9_generate(rgba, W, H, rgb);
     *
     * Width and height must be divisible by 4.
     *
     * License: zlib/public domain
     */

    #ifndef FACET9_H
    #define FACET9_H

    #ifdef __cplusplus
    extern "C" {
    #endif

    /* Generate a normal map from a premultiplied RGBA sprite.
     * Output is an RGB image using the 9-direction palette.
     * Transparent input pixels produce (128, 128, 255) -- forward-facing normal. */
    void facet9_generate(const unsigned char *rgba_in, int width, int height,
                         unsigned char *rgb_out);

    /* Extended version: returns per-pixel class index (0-8) and confidence (0-1).
     * Either class_out or confidence_out may be NULL if not needed. */
    void facet9_classify(const unsigned char *rgba_in, int width, int height,
                         unsigned char *class_out, float *confidence_out);

    /* Default 9-direction normal palette (RGB). */
    """))

    # Palette
    f.write("static const unsigned char facet9_palette[9][3] = {\n")
    names = ["Forward", "Up", "Down", "Left", "Right",
             "Up-Left", "Up-Right", "Down-Left", "Down-Right"]
    for i, (r, g, b) in enumerate(PALETTE):
        f.write(f"    {{{r:3d}, {g:3d}, {b:3d}}},  /* {i}: {names[i]} */\n")
    f.write("};\n\n")

    f.write(textwrap.dedent("""\
    #ifdef __cplusplus
    }
    #endif

    #endif /* FACET9_H */

    #ifdef FACET9_IMPLEMENTATION

    #include <stdlib.h>
    #include <string.h>
    #include <math.h>

    /* ------------------------------------------------------------------ */
    /* Weights (Conv2d + BatchNorm fused)                                  */
    /* ------------------------------------------------------------------ */

    """))

    # Emit all weight arrays
    for lname in layers:
        w, b = layers[lname]
        emit_float_array(f, f'f9_{lname}_w', w)
        emit_float_array(f, f'f9_{lname}_b', b)

    # Helper functions and inference
    f.write(textwrap.dedent("""\
    /* ------------------------------------------------------------------ */
    /* Inference helpers                                                    */
    /* ------------------------------------------------------------------ */

    static void f9_conv3x3_relu(const float *input, float *output,
                                const float *weight, const float *bias,
                                int in_ch, int out_ch, int h, int w)
    {
        for (int oc = 0; oc < out_ch; oc++) {
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) {
                    float sum = bias[oc];
                    for (int ic = 0; ic < in_ch; ic++) {
                        for (int ky = 0; ky < 3; ky++) {
                            int iy = y + ky - 1;
                            if (iy < 0 || iy >= h) continue;
                            for (int kx = 0; kx < 3; kx++) {
                                int ix = x + kx - 1;
                                if (ix < 0 || ix >= w) continue;
                                sum += input[ic * h * w + iy * w + ix]
                                     * weight[(oc * in_ch + ic) * 9 + ky * 3 + kx];
                            }
                        }
                    }
                    output[oc * h * w + y * w + x] = sum > 0.0f ? sum : 0.0f;
                }
            }
        }
    }

    static void f9_conv1x1(const float *input, float *output,
                           const float *weight, const float *bias,
                           int in_ch, int out_ch, int h, int w)
    {
        for (int oc = 0; oc < out_ch; oc++) {
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) {
                    float sum = bias[oc];
                    for (int ic = 0; ic < in_ch; ic++) {
                        sum += input[ic * h * w + y * w + x]
                             * weight[oc * in_ch + ic];
                    }
                    output[oc * h * w + y * w + x] = sum;
                }
            }
        }
    }

    static void f9_maxpool2x2(const float *input, float *output,
                              int channels, int h, int w)
    {
        int oh = h / 2, ow = w / 2;
        for (int c = 0; c < channels; c++) {
            for (int y = 0; y < oh; y++) {
                for (int x = 0; x < ow; x++) {
                    float a = input[c*h*w + (2*y  )*w + 2*x  ];
                    float b = input[c*h*w + (2*y  )*w + 2*x+1];
                    float cc = input[c*h*w + (2*y+1)*w + 2*x  ];
                    float d = input[c*h*w + (2*y+1)*w + 2*x+1];
                    float m = a;
                    if (b > m) m = b;
                    if (cc > m) m = cc;
                    if (d > m) m = d;
                    output[c*oh*ow + y*ow + x] = m;
                }
            }
        }
    }

    static void f9_upsample2x(const float *input, float *output,
                               int channels, int h, int w)
    {
        int oh = h * 2, ow = w * 2;
        for (int c = 0; c < channels; c++) {
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) {
                    float v = input[c*h*w + y*w + x];
                    output[c*oh*ow + (2*y  )*ow + 2*x  ] = v;
                    output[c*oh*ow + (2*y  )*ow + 2*x+1] = v;
                    output[c*oh*ow + (2*y+1)*ow + 2*x  ] = v;
                    output[c*oh*ow + (2*y+1)*ow + 2*x+1] = v;
                }
            }
        }
    }

    static void f9_concat(const float *a, const float *b, float *output,
                          int ch_a, int ch_b, int h, int w)
    {
        int hw = h * w;
        memcpy(output, a, ch_a * hw * sizeof(float));
        memcpy(output + ch_a * hw, b, ch_b * hw * sizeof(float));
    }

    /* ------------------------------------------------------------------ */
    /* Main inference                                                       */
    /* ------------------------------------------------------------------ */

    void facet9_classify(const unsigned char *rgba_in, int width, int height,
                         unsigned char *class_out, float *confidence_out)
    {
        int hw = width * height;
        int h = height, w = width;
        int h2 = h/2, w2 = w/2, hw2 = h2*w2;
        int h4 = h/4, w4 = w/4, hw4 = h4*w4;

        /* Convert premultiplied RGBA uint8 to float CHW.
         * Input is already premultiplied, so just normalize to [0, 1]. */
        float *input = (float*)calloc(4 * hw, sizeof(float));
        for (int i = 0; i < hw; i++) {
            input[0*hw + i] = rgba_in[4*i+0] / 255.0f;
            input[1*hw + i] = rgba_in[4*i+1] / 255.0f;
            input[2*hw + i] = rgba_in[4*i+2] / 255.0f;
            input[3*hw + i] = rgba_in[4*i+3] / 255.0f;
        }

        /* Allocate feature maps */
        float *enc1  = (float*)calloc(32  * hw,  sizeof(float));
        float *pool1 = (float*)calloc(32  * hw2, sizeof(float));
        float *enc2  = (float*)calloc(64  * hw2, sizeof(float));
        float *pool2 = (float*)calloc(64  * hw4, sizeof(float));
        float *enc3  = (float*)calloc(128 * hw4, sizeof(float));

        float *up2   = (float*)calloc(128 * hw2, sizeof(float));
        float *cat2  = (float*)calloc(192 * hw2, sizeof(float));
        float *dec2  = (float*)calloc(64  * hw2, sizeof(float));

        float *up1   = (float*)calloc(64  * hw,  sizeof(float));
        float *cat1  = (float*)calloc(96  * hw,  sizeof(float));
        float *dec1  = (float*)calloc(32  * hw,  sizeof(float));

        float *out   = (float*)calloc(9   * hw,  sizeof(float));

        /* Scratch buffer for conv ping-pong (largest intermediate: 128 * hw4) */
        float *tmp   = (float*)calloc(128 * hw, sizeof(float));

        /* --- Encoder --- */
        f9_conv3x3_relu(input, tmp,  f9_enc1_conv1_w, f9_enc1_conv1_b, 4, 32, h, w);
        f9_conv3x3_relu(tmp,   enc1, f9_enc1_conv2_w, f9_enc1_conv2_b, 32, 32, h, w);

        f9_maxpool2x2(enc1, pool1, 32, h, w);
        f9_conv3x3_relu(pool1, tmp,  f9_enc2_conv1_w, f9_enc2_conv1_b, 32, 64, h2, w2);
        f9_conv3x3_relu(tmp,   enc2, f9_enc2_conv2_w, f9_enc2_conv2_b, 64, 64, h2, w2);

        f9_maxpool2x2(enc2, pool2, 64, h2, w2);
        f9_conv3x3_relu(pool2, tmp,  f9_enc3_conv1_w, f9_enc3_conv1_b, 64, 128, h4, w4);
        f9_conv3x3_relu(tmp,   enc3, f9_enc3_conv2_w, f9_enc3_conv2_b, 128, 128, h4, w4);

        /* --- Decoder --- */
        f9_upsample2x(enc3, up2, 128, h4, w4);
        f9_concat(up2, enc2, cat2, 128, 64, h2, w2);
        f9_conv3x3_relu(cat2, tmp,  f9_dec2_conv1_w, f9_dec2_conv1_b, 192, 64, h2, w2);
        f9_conv3x3_relu(tmp,  dec2, f9_dec2_conv2_w, f9_dec2_conv2_b, 64, 64, h2, w2);

        f9_upsample2x(dec2, up1, 64, h2, w2);
        f9_concat(up1, enc1, cat1, 64, 32, h, w);
        f9_conv3x3_relu(cat1, tmp,  f9_dec1_conv1_w, f9_dec1_conv1_b, 96, 32, h, w);
        f9_conv3x3_relu(tmp,  dec1, f9_dec1_conv2_w, f9_dec1_conv2_b, 32, 32, h, w);

        /* --- Output (no ReLU) --- */
        f9_conv1x1(dec1, out, f9_out_conv_w, f9_out_conv_b, 32, 9, h, w);

    """))

    # Rest of the function (plain C with curly braces -- no f-string)
    f.write(textwrap.dedent("""\
        /* --- Argmax + optional softmax confidence --- */
        for (int i = 0; i < hw; i++) {
            int best = 0;
            float best_val = out[i];
            for (int c = 1; c < 9; c++) {
                float v = out[c * hw + i];
                if (v > best_val) {
                    best_val = v;
                    best = c;
                }
            }

            /* Transparent pixel -> forward-facing normal */
            float alpha = input[3 * hw + i];
            if (alpha < 0.5f / 255.0f) best = 0;

            if (class_out) class_out[i] = (unsigned char)best;

            if (confidence_out) {
                /* Softmax for the winning class */
                float max_logit = best_val;
                float sum_exp = 0.0f;
                for (int c = 0; c < 9; c++) {
                    sum_exp += expf(out[c * hw + i] - max_logit);
                }
                confidence_out[i] = 1.0f / sum_exp;
            }
        }

        /* Cleanup */
        free(input); free(tmp); free(enc1); free(pool1);
        free(enc2); free(pool2); free(enc3);
        free(up2); free(cat2); free(dec2);
        free(up1); free(cat1); free(dec1);
        free(out);
    }

    void facet9_generate(const unsigned char *rgba_in, int width, int height,
                         unsigned char *rgb_out)
    {
        int hw = width * height;
        unsigned char *classes = (unsigned char*)malloc(hw);
        facet9_classify(rgba_in, width, height, classes, NULL);

        for (int i = 0; i < hw; i++) {
            float alpha = rgba_in[4*i+3] / 255.0f;
            if (alpha < 0.5f) {
                /* Transparent -> forward-facing normal */
                rgb_out[3*i+0] = 128;
                rgb_out[3*i+1] = 128;
                rgb_out[3*i+2] = 255;
            } else {
                int c = classes[i];
                rgb_out[3*i+0] = facet9_palette[c][0];
                rgb_out[3*i+1] = facet9_palette[c][1];
                rgb_out[3*i+2] = facet9_palette[c][2];
            }
        }
        free(classes);
    }

    #endif /* FACET9_IMPLEMENTATION */
    """))


def main():
    parser = argparse.ArgumentParser(description='Export trained model to C header')
    parser.add_argument('checkpoint', help='Path to .pt checkpoint')
    parser.add_argument('output', nargs='?', default='../tools/facet9.h',
                        help='Output .h path (default: ../tools/facet9.h)')
    args = parser.parse_args()

    device = torch.device('cpu')
    model = TinyUNet()

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    print(f"Loaded checkpoint from epoch {ckpt['epoch']}, "
          f"val_loss={ckpt.get('best_val_loss', '?')}")

    export_header(model, args.output)


if __name__ == '__main__':
    main()
