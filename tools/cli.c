/*
 * cli.c -- Command-line normal map generator using facet9.
 *
 * Build:
 *   cc -O2 -o facet9 cli.c -lm
 *
 * Usage:
 *   ./facet9 input.png output.png
 *
 * Requires cute_png.h in the parent directory and facet9.h in this directory.
 */

#include <stdio.h>
#include <stdlib.h>

#define CUTE_PNG_IMPLEMENTATION
#include "cute_png.h"

#define FACET9_IMPLEMENTATION
#include "facet9.h"

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "Usage: %s input.png output.png\n", argv[0]);
        return 1;
    }

    const char *in_path = argv[1];
    const char *out_path = argv[2];

    /* Load input sprite as RGBA */
    cp_image_t img = cp_load_png(in_path);
    if (!img.pix) {
        fprintf(stderr, "Error: failed to load %s: %s\n", in_path, cp_error_reason);
        return 1;
    }

    int w = img.w;
    int h = img.h;

    /* Pad to next multiple of 4 */
    int pw = (w + 3) & ~3;
    int ph = (h + 3) & ~3;

    /* Convert cp_pixel_t array to flat RGBA bytes with premultiplied alpha,
     * padding extra pixels with transparent black */
    unsigned char *rgba = (unsigned char *)calloc(pw * ph * 4, 1);
    if (!rgba) {
        fprintf(stderr, "Error: out of memory\n");
        cp_free_png(&img);
        return 1;
    }

    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int si = y * w + x;
            int di = y * pw + x;
            float a = img.pix[si].a / 255.0f;
            rgba[4*di+0] = (unsigned char)(img.pix[si].r * a + 0.5f);
            rgba[4*di+1] = (unsigned char)(img.pix[si].g * a + 0.5f);
            rgba[4*di+2] = (unsigned char)(img.pix[si].b * a + 0.5f);
            rgba[4*di+3] = img.pix[si].a;
        }
    }
    cp_free_png(&img);

    /* Generate normal map on padded image */
    unsigned char *rgb_out = (unsigned char *)malloc(pw * ph * 3);
    if (!rgb_out) {
        fprintf(stderr, "Error: out of memory\n");
        free(rgba);
        return 1;
    }

    printf("Generating normal map for %dx%d image...\n", w, h);
    facet9_generate(rgba, pw, ph, rgb_out);

    /* Convert RGB output to cp_image_t, cropping back to original size */
    cp_image_t out_img;
    out_img.w = w;
    out_img.h = h;
    out_img.pix = (cp_pixel_t *)malloc(w * h * sizeof(cp_pixel_t));
    if (!out_img.pix) {
        fprintf(stderr, "Error: out of memory\n");
        free(rgb_out);
        free(rgba);
        return 1;
    }

    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int si = y * pw + x;
            int di = y * w + x;
            out_img.pix[di].r = rgb_out[3*si+0];
            out_img.pix[di].g = rgb_out[3*si+1];
            out_img.pix[di].b = rgb_out[3*si+2];
            out_img.pix[di].a = rgba[4*si+3];
        }
    }

    if (!cp_save_png(out_path, &out_img)) {
        fprintf(stderr, "Error: failed to write %s: %s\n", out_path, cp_error_reason);
        free(out_img.pix);
        free(rgb_out);
        free(rgba);
        return 1;
    }

    printf("Wrote %s\n", out_path);

    free(out_img.pix);
    free(rgb_out);
    free(rgba);
    return 0;
}
