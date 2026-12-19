// Fair Cairo benchmark: parses the exact same SVG via nanosvg (same cubics, colors,
// fill rules, and stroke attributes as strip102's Path+SVG.swift), pre-records Cairo
// paths outside timing, and replays clear + flat fill/stroke ops in pure C.

#include <cairo.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NANOSVG_IMPLEMENTATION
#include "nanosvg/src/nanosvg.h"

typedef struct {
  cairo_path_t *path;
  double r, g, b;
  int is_stroke;
  cairo_fill_rule_t fill_rule;
  double stroke_width;
  cairo_line_cap_t line_cap;
  cairo_line_join_t line_join;
  double miter_limit;
} CairoDrawOp;

static int cmp_double(const void *a, const void *b) {
  double da = *(const double *)a;
  double db = *(const double *)b;
  return (da > db) - (da < db);
}

static double now_seconds(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void decode_color(unsigned int c, double *r, double *g, double *b) {
  *r = (double)((c >> 0) & 0xFF) / 255.0;
  *g = (double)((c >> 8) & 0xFF) / 255.0;
  *b = (double)((c >> 16) & 0xFF) / 255.0;
}

int main(int argc, char **argv) {
  const char *filename = argc > 1 ? argv[1] : "tiger.svg";
  double scale = argc > 2 ? atof(argv[2]) : 1.0;
  int iterations = argc > 3 ? atoi(argv[3]) : 1000;
  if (scale <= 0.0 || iterations <= 0) {
    fprintf(stderr, "usage: %s [svg_path] [scale] [iterations]\n", argv[0]);
    return 1;
  }

  NSVGimage *image = nsvgParseFromFile(filename, "px", 96.0f);
  if (!image) {
    fprintf(stderr, "failed to parse %s\n", filename);
    return 1;
  }

  int width = (int)ceil((double)image->width * scale);
  int height = (int)ceil((double)image->height * scale);

  cairo_surface_t *surface = cairo_image_surface_create(CAIRO_FORMAT_ARGB32, width, height);
  cairo_t *ctx = cairo_create(surface);
  cairo_set_tolerance(ctx, 0.1);
  cairo_scale(ctx, scale, scale);

  // Build flat op list matching Path+SVG.swift (outside timed loop).
  size_t cap = 512, count = 0;
  CairoDrawOp *ops = (CairoDrawOp *)malloc(cap * sizeof(CairoDrawOp));

  for (NSVGshape *s = image->shapes; s != NULL; s = s->next) {
    int has_fill = s->fill.type != NSVG_PAINT_NONE;
    int has_stroke = s->stroke.type != NSVG_PAINT_NONE && s->strokeWidth > 0.0f;
    if (!(s->flags & NSVG_FLAGS_VISIBLE) || (!has_fill && !has_stroke)) {
      continue;
    }

    cairo_new_path(ctx);
    int has_pts = 0;
    for (NSVGpath *p = s->paths; p != NULL; p = p->next) {
      if (p->npts <= 0 || !p->pts) continue;
      has_pts = 1;
      cairo_move_to(ctx, p->pts[0], p->pts[1]);
      for (int i = 0; i < p->npts - 1; i += 3) {
        float *c = &p->pts[i * 2];
        cairo_curve_to(ctx, c[2], c[3], c[4], c[5], c[6], c[7]);
      }
      if (p->closed) {
        cairo_close_path(ctx);
      }
    }
    if (!has_pts) continue;

    if (has_fill) {
      if (count == cap) {
        cap *= 2;
        ops = (CairoDrawOp *)realloc(ops, cap * sizeof(CairoDrawOp));
      }
      CairoDrawOp *op = &ops[count++];
      op->path = cairo_copy_path(ctx);
      decode_color(s->fill.color, &op->r, &op->g, &op->b);
      op->is_stroke = 0;
      op->fill_rule =
          s->fillRule == NSVG_FILLRULE_EVENODD ? CAIRO_FILL_RULE_EVEN_ODD : CAIRO_FILL_RULE_WINDING;
    }

    if (has_stroke) {
      if (count == cap) {
        cap *= 2;
        ops = (CairoDrawOp *)realloc(ops, cap * sizeof(CairoDrawOp));
      }
      CairoDrawOp *op = &ops[count++];
      op->path = cairo_copy_path(ctx);
      decode_color(s->stroke.color, &op->r, &op->g, &op->b);
      op->is_stroke = 1;
      op->stroke_width = (double)s->strokeWidth;
      op->line_cap = s->strokeLineCap == NSVG_CAP_ROUND    ? CAIRO_LINE_CAP_ROUND
                     : s->strokeLineCap == NSVG_CAP_SQUARE ? CAIRO_LINE_CAP_SQUARE
                                                           : CAIRO_LINE_CAP_BUTT;
      op->line_join = s->strokeLineJoin == NSVG_JOIN_ROUND   ? CAIRO_LINE_JOIN_ROUND
                      : s->strokeLineJoin == NSVG_JOIN_BEVEL ? CAIRO_LINE_JOIN_BEVEL
                                                             : CAIRO_LINE_JOIN_MITER;
      op->miter_limit = s->miterLimit > 0.0f ? (double)s->miterLimit : 4.0;
    }
  }
  nsvgDelete(image);

  double *durations = (double *)malloc((size_t)iterations * sizeof(double));
  double total = 0.0;

  for (int iter = 0; iter < iterations; iter++) {
    double start = now_seconds();

    cairo_set_operator(ctx, CAIRO_OPERATOR_CLEAR);
    cairo_paint(ctx);
    cairo_set_operator(ctx, CAIRO_OPERATOR_OVER);

    for (size_t i = 0; i < count; i++) {
      const CairoDrawOp *op = &ops[i];
      cairo_new_path(ctx);
      cairo_append_path(ctx, op->path);
      cairo_set_source_rgb(ctx, op->r, op->g, op->b);
      if (op->is_stroke) {
        cairo_set_line_width(ctx, op->stroke_width);
        cairo_set_line_cap(ctx, op->line_cap);
        cairo_set_line_join(ctx, op->line_join);
        cairo_set_miter_limit(ctx, op->miter_limit);
        cairo_stroke(ctx);
      } else {
        cairo_set_fill_rule(ctx, op->fill_rule);
        cairo_fill(ctx);
      }
    }

    double dt = now_seconds() - start;
    durations[iter] = dt;
    total += dt;
  }

  qsort(durations, (size_t)iterations, sizeof(double), cmp_double);
  double avg = total / (double)iterations;
  double p50 = durations[(int)((iterations - 1) * 0.50)];
  double p90 = durations[(int)((iterations - 1) * 0.90)];
  double p99 = durations[(int)((iterations - 1) * 0.99)];

  printf(
      "bench %s x%d (Cairo C + nanosvg, %.2gx, %zu ops): total=%.6fs avg=%.3fms\n"
      "  min=%.3fms p50=%.3fms p90=%.3fms p99=%.3fms max=%.3fms\n",
      filename, iterations, scale, count, total, avg * 1000.0,
      durations[0] * 1000.0, p50 * 1000.0, p90 * 1000.0, p99 * 1000.0,
      durations[iterations - 1] * 1000.0);

  for (size_t i = 0; i < count; i++) {
    cairo_path_destroy(ops[i].path);
  }
  free(ops);
  free(durations);
  cairo_destroy(ctx);
  cairo_surface_destroy(surface);
  return 0;
}
