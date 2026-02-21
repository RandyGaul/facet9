/*
 * visualize.c -- Visual evaluation of facet9 normal maps with real-time lighting.
 *
 * Runs facet9 inference on test sprites, compares against ground-truth normals,
 * and renders an interactive Lambertian lighting preview using Cute Framework.
 *
 * Build:
 *   cmake -B build -DFACET9_BUILD_VISUALIZE=ON
 *   cmake --build build --config Release --target visualize
 *
 * Usage:
 *   ./visualize ../dataset/golden_test/sprites ../dataset/golden_test/normals
 *
 * Controls:
 *   Left/Right arrows  -- cycle through test images
 *   Space              -- toggle auto-rotating light
 *   Mouse              -- manual light direction
 *   C                  -- toggle confidence heatmap overlay
 *   Escape             -- quit
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define FACET9_IMPLEMENTATION
#include "facet9.h"

#include "cute_png.h"

#include <cute.h>

#define MAX_IMAGES 256
#define DISPLAY_SCALE 4
#define WIN_W 1100
#define WIN_H 700

/* 3D unit normal vectors for each direction index */
static const float normals_3d[9][3] = {
    { 0.0f,       0.0f,       1.0f},       /* 0: Forward */
    { 0.0f,       0.70711f,   0.70711f},   /* 1: Up */
    { 0.0f,      -0.70711f,   0.70711f},   /* 2: Down */
    {-0.70711f,   0.0f,       0.70711f},   /* 3: Left */
    { 0.70711f,   0.0f,       0.70711f},   /* 4: Right */
    {-0.57735f,   0.57735f,   0.57735f},   /* 5: Up-Left */
    { 0.57735f,   0.57735f,   0.57735f},   /* 6: Up-Right */
    {-0.57735f,  -0.57735f,   0.57735f},   /* 7: Down-Left */
    { 0.57735f,  -0.57735f,   0.57735f},   /* 8: Down-Right */
};

typedef struct
{
    unsigned char *rgba;     /* original sprite RGBA */
    unsigned char *pred;     /* predicted class indices */
    unsigned char *truth;    /* ground-truth class indices (or NULL) */
    float         *conf;     /* confidence per pixel */
    int            w, h;
    char           name[128];
} TestImage;

static TestImage images[MAX_IMAGES];
static int       num_images = 0;
static int       cur_image = 0;
static float     light_angle = 0.0f;
static int       auto_rotate = 1;
static int       show_confidence = 0;

static int ends_with_png(const char *s) {
    size_t len = strlen(s);
    if (len < 4) return 0;
    return strcmp(s + len - 4, ".png") == 0 || strcmp(s + len - 4, ".PNG") == 0;
}

/* Load a PNG from CF's virtual file system using cp_load_png_mem. */
static cp_image_t load_png_vfs(const char *virtual_path)
{
    cp_image_t img = { 0 };
    size_t size = 0;
    void *data = cf_fs_read_entire_file_to_memory(virtual_path, &size);
    if (!data) return img;
    img = cp_load_png_mem(data, (int)size);
    cf_free(data);
    return img;
}

static void load_test_images(const char *sprite_dir, const char *normal_dir)
{
    const char **list = cf_fs_enumerate_directory(sprite_dir);
    if (!list) { fprintf(stderr, "Cannot enumerate %s\n", sprite_dir); return; }

    for (const char **it = list; *it && num_images < MAX_IMAGES; ++it) {
        const char *filename = *it;
        if (!ends_with_png(filename)) continue;

        /* Load sprite via CF VFS + cute_png */
        char vpath[512];
        snprintf(vpath, sizeof(vpath), "%s/%s", sprite_dir, filename);

        cp_image_t cp_img = load_png_vfs(vpath);
        if (!cp_img.pix) continue;
        int orig_w = cp_img.w, orig_h = cp_img.h;

        /* Pad to next multiple of 4 for inference */
        int w = (orig_w + 3) & ~3;
        int h = (orig_h + 3) & ~3;

        /* Convert cp_pixel_t to flat RGBA bytes (padded size, transparent padding) */
        unsigned char *rgba = (unsigned char *)calloc(w * h * 4, 1);
        for (int y = 0; y < orig_h; y++) {
            for (int x = 0; x < orig_w; x++) {
                int si = y * orig_w + x;
                int di = y * w + x;
                rgba[4*di+0] = cp_img.pix[si].r;
                rgba[4*di+1] = cp_img.pix[si].g;
                rgba[4*di+2] = cp_img.pix[si].b;
                rgba[4*di+3] = cp_img.pix[si].a;
            }
        }
        cp_free_png(&cp_img);

        /* Premultiply alpha */
        for (int i = 0; i < w * h; i++) {
            float a = rgba[4*i+3] / 255.0f;
            rgba[4*i+0] = (unsigned char)(rgba[4*i+0] * a + 0.5f);
            rgba[4*i+1] = (unsigned char)(rgba[4*i+1] * a + 0.5f);
            rgba[4*i+2] = (unsigned char)(rgba[4*i+2] * a + 0.5f);
        }

        TestImage *img = &images[num_images];
        img->rgba = rgba;
        img->w = w;
        img->h = h;
        strncpy(img->name, filename, sizeof(img->name) - 1);

        /* Run inference */
        img->pred = (unsigned char *)malloc(w * h);
        img->conf = (float *)malloc(w * h * sizeof(float));
        facet9_classify(rgba, w, h, img->pred, img->conf);

        /* Try to load ground truth */
        img->truth = NULL;
        if (normal_dir) {
            char nvpath[512];
            snprintf(nvpath, sizeof(nvpath), "%s/%s", normal_dir, filename);
            cp_image_t cp_nimg = load_png_vfs(nvpath);
            if (cp_nimg.pix && cp_nimg.w == orig_w && cp_nimg.h == orig_h) {
                img->truth = (unsigned char *)calloc(w * h, 1);
                memset(img->truth, 255, w * h); /* default ignore */
                for (int y = 0; y < orig_h; y++) {
                    for (int x = 0; x < orig_w; x++) {
                        int si = y * orig_w + x;
                        int di = y * w + x;
                        if (cp_nimg.pix[si].a < 128) {
                            continue; /* already 255 = ignore */
                        }
                        /* Nearest palette match */
                        int best = 0;
                        int best_dist = 999999;
                        for (int c = 0; c < 9; c++) {
                            int dr = (int)cp_nimg.pix[si].r - facet9_palette[c][0];
                            int dg = (int)cp_nimg.pix[si].g - facet9_palette[c][1];
                            int db = (int)cp_nimg.pix[si].b - facet9_palette[c][2];
                            int dist = dr*dr + dg*dg + db*db;
                            if (dist < best_dist) { best_dist = dist; best = c; }
                        }
                        img->truth[di] = (unsigned char)best;
                    }
                }
                cp_free_png(&cp_nimg);
            } else if (cp_nimg.pix) {
                cp_free_png(&cp_nimg);
            }
        }

        num_images++;
    }
    cf_fs_free_enumerated_directory(list);
    printf("Loaded %d test images\n", num_images);
}

static void print_metrics(void)
{
    /* Per-class precision/recall across all images with ground truth */
    int tp[9] = {0}, fp[9] = {0}, fn[9] = {0};
    int low_conf_count = 0, total_opaque = 0;

    for (int n = 0; n < num_images; n++) {
        TestImage *img = &images[n];
        if (!img->truth) continue;
        for (int i = 0; i < img->w * img->h; i++) {
            if (img->truth[i] == 255) continue;  /* ignore transparent */
            if (img->rgba[4*i+3] < 128) continue;
            total_opaque++;
            int p = img->pred[i];
            int t = img->truth[i];
            if (p == t) tp[p]++;
            else { fp[p]++; fn[t]++; }
            if (img->conf[i] < 0.5f) low_conf_count++;
        }
    }

    const char *names[] = {"Forward","Up","Down","Left","Right",
                           "Up-Left","Up-Right","Down-Left","Down-Right"};
    printf("\n%-12s  %8s  %8s  %8s\n", "Direction", "Precision", "Recall", "Support");
    printf("--------------------------------------------\n");
    for (int c = 0; c < 9; c++) {
        int support = tp[c] + fn[c];
        float prec = (tp[c] + fp[c]) > 0 ? (float)tp[c] / (tp[c] + fp[c]) : 0;
        float rec  = support > 0 ? (float)tp[c] / support : 0;
        printf("%-12s  %8.3f  %8.3f  %8d\n", names[c], prec, rec, support);
    }
    if (total_opaque > 0) {
        printf("\nLow-confidence pixels (<0.5): %d / %d (%.1f%%)\n",
               low_conf_count, total_opaque, 100.0f * low_conf_count / total_opaque);
    }
}

static float dot3(const float *a, const float *b)
{
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

/* Render a test image with Lambertian shading into CF_Pixel buffer. */
static CF_Pixel *render_lit(TestImage *img, float lx, float ly, float lz, int show_conf)
{
    int w = img->w, h = img->h;
    CF_Pixel *pixels = (CF_Pixel *)calloc(w * h, sizeof(CF_Pixel));
    float light[3] = {lx, ly, lz};
    float len = sqrtf(light[0]*light[0] + light[1]*light[1] + light[2]*light[2]);
    if (len > 0) { light[0] /= len; light[1] /= len; light[2] /= len; }

    for (int i = 0; i < w * h; i++) {
        float a = img->rgba[4*i+3] / 255.0f;
        if (a < 0.5f) {
            pixels[i] = cf_make_pixel_rgba(0, 0, 0, 0);
            continue;
        }

        int cls = img->pred[i];
        float ndotl = dot3(normals_3d[cls], light);
        if (ndotl < 0) ndotl = 0;

        /* Ambient + diffuse */
        float shade = 0.15f + 0.85f * ndotl;

        /* Use original sprite color modulated by shading */
        float r = (img->rgba[4*i+0] / 255.0f) / a;  /* un-premultiply */
        float g = (img->rgba[4*i+1] / 255.0f) / a;
        float b = (img->rgba[4*i+2] / 255.0f) / a;

        r *= shade; g *= shade; b *= shade;

        /* Confidence overlay */
        if (show_conf && img->conf[i] < 0.5f) {
            float t = 1.0f - img->conf[i] / 0.5f;
            r = r * (1.0f - t) + 1.0f * t;
            g = g * (1.0f - t);
            b = b * (1.0f - t);
        }

        pixels[i] = cf_make_pixel_rgba(
            (uint8_t)(fminf(r, 1.0f) * 255),
            (uint8_t)(fminf(g, 1.0f) * 255),
            (uint8_t)(fminf(b, 1.0f) * 255),
            255
        );
    }
    return pixels;
}

/* Render normal-map visualization into CF_Pixel buffer. */
static CF_Pixel *render_normals(TestImage *img, int use_truth)
{
    int w = img->w, h = img->h;
    CF_Pixel *pixels = (CF_Pixel *)calloc(w * h, sizeof(CF_Pixel));
    unsigned char *src = use_truth ? img->truth : img->pred;
    if (!src) src = img->pred;

    for (int i = 0; i < w * h; i++) {
        float a = img->rgba[4*i+3] / 255.0f;
        if (a < 0.5f || (use_truth && src[i] == 255)) {
            pixels[i] = cf_make_pixel_rgba(0, 0, 0, 0);
            continue;
        }
        int cls = src[i];
        pixels[i] = cf_make_pixel_rgba(
            facet9_palette[cls][0],
            facet9_palette[cls][1],
            facet9_palette[cls][2],
            255
        );
    }
    return pixels;
}

int main(int argc, char **argv)
{
    const char *sprite_dir = argc > 1 ? argv[1] : "dataset/golden_test/sprites";
    const char *normal_dir = argc > 2 ? argv[2] : "dataset/golden_test/normals";

    /* Create window with Cute Framework (must be before fs operations) */
    CF_Result result = cf_make_app("facet9 visualizer", 0, 0, 0,
                                   WIN_W, WIN_H,
                                   CF_APP_OPTIONS_WINDOW_POS_CENTERED_BIT,
                                   argv[0]);
    if (cf_is_error(result)) {
        fprintf(stderr, "Failed to create window: %s\n", result.details);
        return 1;
    }

    /* Mount the project root (one level up from tools/) so dataset/ is accessible */
    const char *base = cf_fs_get_base_directory();
    char project_root[512];
    snprintf(project_root, sizeof(project_root), "%s..", base);
    cf_fs_mount(project_root, "/", true);

    load_test_images(sprite_dir, normal_dir);
    print_metrics();

    if (num_images == 0) {
        fprintf(stderr, "No test images found in %s\n", sprite_dir);
        cf_destroy_app();
        return 1;
    }

    /* Create sprites for each panel (we'll update pixels each frame) */
    TestImage *first = &images[0];
    CF_Pixel *dummy = (CF_Pixel *)calloc(first->w * first->h, sizeof(CF_Pixel));
    CF_Sprite lit_spr = cf_make_easy_sprite_from_pixels(dummy, first->w, first->h);
    CF_Sprite pred_spr = cf_make_easy_sprite_from_pixels(dummy, first->w, first->h);
    CF_Sprite truth_spr = cf_make_easy_sprite_from_pixels(dummy, first->w, first->h);
    free(dummy);

    int prev_image = -1;

    while (cf_app_is_running()) {
        cf_app_update(NULL);

        float dt = CF_DELTA_TIME;

        /* Input */
        if (cf_key_just_pressed(CF_KEY_ESCAPE)) cf_app_signal_shutdown();
        if (cf_key_just_pressed(CF_KEY_RIGHT)) cur_image = (cur_image + 1) % num_images;
        if (cf_key_just_pressed(CF_KEY_LEFT))  cur_image = (cur_image + num_images - 1) % num_images;
        if (cf_key_just_pressed(CF_KEY_SPACE)) auto_rotate = !auto_rotate;
        if (cf_key_just_pressed(CF_KEY_C))     show_confidence = !show_confidence;

        if (auto_rotate) light_angle += dt * 1.5f;

        /* Light direction */
        float lx, ly, lz;
        if (auto_rotate) {
            lx = cosf(light_angle);
            ly = sinf(light_angle);
            lz = 0.6f;
        } else {
            float mx = cf_mouse_x() / WIN_W * 2.0f - 1.0f;
            float my = -(cf_mouse_y() / WIN_H * 2.0f - 1.0f);
            lx = mx;
            ly = my;
            lz = 0.6f;
        }

        TestImage *img = &images[cur_image];

        /* Recreate sprites if image size changed */
        if (prev_image >= 0 && (images[prev_image].w != img->w || images[prev_image].h != img->h)) {
            cf_easy_sprite_unload(&lit_spr);
            cf_easy_sprite_unload(&pred_spr);
            cf_easy_sprite_unload(&truth_spr);
            CF_Pixel *d = (CF_Pixel *)calloc(img->w * img->h, sizeof(CF_Pixel));
            lit_spr = cf_make_easy_sprite_from_pixels(d, img->w, img->h);
            pred_spr = cf_make_easy_sprite_from_pixels(d, img->w, img->h);
            truth_spr = cf_make_easy_sprite_from_pixels(d, img->w, img->h);
            free(d);
        }

        /* Render pixel buffers */
        CF_Pixel *lit_pixels = render_lit(img, lx, ly, lz, show_confidence);
        CF_Pixel *pred_pixels = render_normals(img, 0);
        CF_Pixel *truth_pixels = render_normals(img, 1);

        /* Update sprite pixel data */
        cf_easy_sprite_update_pixels(&lit_spr, lit_pixels);
        cf_easy_sprite_update_pixels(&pred_spr, pred_pixels);
        cf_easy_sprite_update_pixels(&truth_spr, truth_pixels);

        free(lit_pixels);
        free(pred_pixels);
        free(truth_pixels);

        /* Layout: 3 panels side by side, scaled up */
        float scale = (float)DISPLAY_SCALE;
        float panel_w = img->w * scale;
        float gap = 16.0f;
        float total_w = panel_w * 3 + gap * 2;
        float x0 = -total_w / 2.0f + panel_w / 2.0f;

        /* Draw lit panel */
        cf_draw_push();
        cf_draw_translate(x0, 0);
        cf_draw_scale(scale, scale);
        cf_draw_sprite(&lit_spr);
        cf_draw_pop();

        /* Draw predicted normals */
        cf_draw_push();
        cf_draw_translate(x0 + panel_w + gap, 0);
        cf_draw_scale(scale, scale);
        cf_draw_sprite(&pred_spr);
        cf_draw_pop();

        /* Draw ground truth normals */
        cf_draw_push();
        cf_draw_translate(x0 + (panel_w + gap) * 2, 0);
        cf_draw_scale(scale, scale);
        cf_draw_sprite(&truth_spr);
        cf_draw_pop();

        /* Draw soft light indicator behind the lit panel */
        {
            float panel_h = img->h * scale;
            float orbit_r = (panel_w > panel_h ? panel_w : panel_h) * 0.55f + 40.0f;
            float light_cx = x0 + lx * orbit_r;
            float light_cy = ly * orbit_r;
            CF_V2 light_pos = { light_cx, light_cy };

            cf_draw_push_layer(-1);
            cf_draw_push_color(cf_make_color_rgba_f(1.0f, 1.0f, 0.8f, 0.6f));
            cf_draw_push_shape_aa(100.0f);
            cf_draw_circle_fill2(light_pos, 0);
            cf_draw_pop_shape_aa();
            cf_draw_pop_color();
            cf_draw_pop_layer();
        }

        prev_image = cur_image;

        cf_app_draw_onto_screen(true);
    }

    cf_easy_sprite_unload(&lit_spr);
    cf_easy_sprite_unload(&pred_spr);
    cf_easy_sprite_unload(&truth_spr);
    cf_destroy_app();

    /* Cleanup */
    for (int i = 0; i < num_images; i++) {
        free(images[i].rgba);
        free(images[i].pred);
        free(images[i].conf);
        free(images[i].truth);
    }

    return 0;
}
