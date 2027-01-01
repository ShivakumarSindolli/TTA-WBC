/**
 * wbc_dash_ui.h - the six dashboard screens (light theme, RGB565 800x480, CPU drawing, no malloc).
 * Included by wbc_dash.c (board) and by tests/dash_preview.c (laptop preview images), so both run the same code.
 * The includer defines FB (frame buffer pointer) and includes wbc_dash_params.h first.
 *
 * Numbers on the screens come from two places only:
 *   WBC_BENCH[]  the recorded 2,000-cell board benchmark (generated from runs_wbc_board/compare_2000.json)
 *   wbc_live_t   measurements this board makes while it runs (DWT cycle counter, counters, linker symbols)
 * A value that is not available is not drawn.
 */
#ifndef WBC_DASH_UI_H
#define WBC_DASH_UI_H
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "wbc_font.h"

#define SCR_W 800
#define SCR_H 480
#define HDR_H 56
#define NAV_Y 416
#define NAV_H (SCR_H - NAV_Y)
#define N_SCREENS 6

enum { SCR_LIVE, SCR_PERF, SCR_SPEED, SCR_CONF, SCR_DIST, SCR_HW };
static const char *const SCREEN_NAMES[N_SCREENS] = { "Live", "Performance", "Speed", "Confusion", "Classes", "Hardware" };

/* ------------------------------------------------------------------ colours (light theme) */
#define RGB565(r, g, b) ((uint16_t)((((r) & 0xF8) << 8) | (((g) & 0xFC) << 3) | ((b) >> 3)))
#define HEX565(h)       RGB565(((h) >> 16) & 0xFF, ((h) >> 8) & 0xFF, (h) & 0xFF)
#define C_WHITE   HEX565(0xFFFFFF)
#define C_BG      HEX565(0xF5F7FA)
#define C_BLUE    HEX565(0x2563EB)
#define C_TEAL    HEX565(0x0D9488)
#define C_NAVY    HEX565(0x172554)
#define C_MUTED   HEX565(0x64748B)
#define C_FAINT   HEX565(0x94A3B8)
#define C_BORDER  HEX565(0xE2E8F0)
#define C_SHADOW  HEX565(0xE6EAF0)
#define C_GRID    HEX565(0xEEF2F6)
#define C_PURPLE  HEX565(0x7C3AED)
#define C_ORANGE  HEX565(0xEA580C)
#define C_GREEN   HEX565(0x16A34A)
#define C_RED     HEX565(0xDC2626)
#define C_AMBER   HEX565(0xD97706)
#define C_GREEN_T HEX565(0xDCFCE7)
#define C_AMBER_T HEX565(0xFEF3C7)
#define C_RED_T   HEX565(0xFEE2E2)
#define C_BLUE_T  HEX565(0xDBEAFE)
#define C_TEAL_T  HEX565(0xCCFBF1)
static const uint16_t METHOD_COL[2] = { C_BLUE, C_TEAL };
static const char *const METHOD_NAME[2] = { "Source", "TTA8 + LAME" };

/* ------------------------------------------------------------------ live state (written by wbc_dash.c) */
typedef struct
{
  uint32_t n;                       /* cells classified since start-up */
  int      top[2];                  /* [0] Source, [1] TTA8+LAME */
  float    p[2][WBC_N_CLASSES];
  uint32_t npu_src_us, npu_all_us;  /* this cell: identity run, all 8 runs */
  uint32_t pre_us, views_us, lame_us, board_us, draw_us;
  uint64_t sum_npu_src_us, sum_npu_all_us, sum_board_us, sum_m55_us, sum_npu_busy_us;
  uint32_t min_npu_src_us, max_npu_src_us;
  uint32_t agree;
  uint32_t cnt[2][WBC_N_CLASSES];
  uint32_t t_first_ms, t_now_ms;    /* HAL tick at the first cell, now */
  int      npu_ok, lcd_ok, touch_ok, usb_link, have_cell;
  uint32_t cpu_hz, ram_static, ram_total;
  uint32_t lame_ring_bytes;
} wbc_live_t;

/* ------------------------------------------------------------------ primitives */
static inline uint16_t mix565(uint16_t bg, uint16_t fg, unsigned a /* 0..255 */)
{
  unsigned rb = ((((fg >> 11) & 31) * a + ((bg >> 11) & 31) * (255 - a)) / 255);
  unsigned gg = ((((fg >> 5) & 63) * a + ((bg >> 5) & 63) * (255 - a)) / 255);
  unsigned bb = (((fg & 31) * a + (bg & 31) * (255 - a)) / 255);
  return (uint16_t)((rb << 11) | (gg << 5) | bb);
}

static void fill(int x, int y, int w, int h, uint16_t c)
{
  if (x < 0) { w += x; x = 0; }
  if (y < 0) { h += y; y = 0; }
  if (x + w > SCR_W) w = SCR_W - x;
  if (y + h > SCR_H) h = SCR_H - y;
  if (w <= 0 || h <= 0) return;
  uint32_t c2 = ((uint32_t)c << 16) | c;
  for (int j = 0; j < h; j++)
  {
    volatile uint16_t *p = FB + (y + j) * SCR_W + x;
    int i = 0;
    if (((uintptr_t)p & 2U) && w > 0) { p[0] = c; i = 1; }
    volatile uint32_t *q = (volatile uint32_t *)(p + i);
    for (; i + 1 < w; i += 2) *q++ = c2;
    if (i < w) p[i] = c;
  }
}

static inline void plot_a(int x, int y, uint16_t c, unsigned a)
{
  if (x < 0 || y < 0 || x >= SCR_W || y >= SCR_H || a == 0) return;
  volatile uint16_t *p = FB + y * SCR_W + x;
  *p = (a >= 255) ? c : mix565(*p, c, a);
}

/* coverage (0..255) of pixel (px,py) inside a circle of radius r centred at (cx,cy), 4x4 supersampling */
static unsigned circ_cov(float cx, float cy, float r, int px, int py)
{
  unsigned n = 0;
  for (int sy = 0; sy < 4; sy++)
    for (int sx = 0; sx < 4; sx++)
    {
      float dx = px + (sx + 0.5f) / 4.0f - cx, dy = py + (sy + 0.5f) / 4.0f - cy;
      n += (dx * dx + dy * dy) <= r * r;
    }
  return n * 255U / 16U;
}

/* filled rounded rectangle with anti-aliased corners */
static void rrect(int x, int y, int w, int h, int r, uint16_t c)
{
  if (r * 2 > h) r = h / 2;
  if (r * 2 > w) r = w / 2;
  fill(x + r, y, w - 2 * r, h, c);
  fill(x, y + r, r, h - 2 * r, c);
  fill(x + w - r, y + r, r, h - 2 * r, c);
  for (int j = 0; j < r; j++)
    for (int i = 0; i < r; i++)
    {
      unsigned a = circ_cov((float)r, (float)r, (float)r, i, j);
      plot_a(x + i, y + j, c, a);
      plot_a(x + w - 1 - i, y + j, c, a);
      plot_a(x + i, y + h - 1 - j, c, a);
      plot_a(x + w - 1 - i, y + h - 1 - j, c, a);
    }
}

static void card(int x, int y, int w, int h)
{
  rrect(x, y + 2, w, h, 12, C_SHADOW);           /* soft shadow */
  rrect(x, y, w, h, 12, C_BORDER);
  rrect(x + 1, y + 1, w - 2, h - 2, 11, C_WHITE);
}

static void hline(int x, int y, int w, uint16_t c) { fill(x, y, w, 1, c); }

/* ------------------------------------------------------------------ text (4-bit anti-aliased Inter) */
static int text_w(const char *s, const wbc_font_t *f)
{
  int w = 0;
  for (; *s; s++)
  {
    int ch = (*s < 32 || *s > 126) ? '?' : *s;
    w += f->g[ch - 32].adv;
  }
  return w;
}

/* y = top of the text line; returns the x after the text */
static int text(int x, int y, const char *s, const wbc_font_t *f, uint16_t col)
{
  for (; *s; s++)
  {
    int ch = (*s < 32 || *s > 126) ? '?' : *s;
    const wbc_glyph_t *g = &f->g[ch - 32];
    const uint8_t *b = f->bits + g->off;
    for (int r = 0; r < g->h; r++)
      for (int c = 0; c < g->w; c++)
      {
        int k = r * g->w + c;
        unsigned a4 = (k & 1) ? (b[k >> 1] & 15U) : (b[k >> 1] >> 4);
        if (a4) plot_a(x + g->xo + c, y + g->yo + r, col, a4 * 17U);
      }
    x += g->adv;
  }
  return x;
}
static void text_c(int x, int w, int y, const char *s, const wbc_font_t *f, uint16_t col)
{
  text(x + (w - text_w(s, f)) / 2, y, s, f, col);
}
static void text_r(int xr, int y, const char *s, const wbc_font_t *f, uint16_t col)
{
  text(xr - text_w(s, f), y, s, f, col);
}

/* pill-shaped label */
static void pill(int x, int y, const char *s, const wbc_font_t *f, uint16_t fg, uint16_t bg)
{
  int w = text_w(s, f) + 24, h = f->height + 8;
  rrect(x, y, w, h, h / 2, bg);
  text(x + 12, y + 4, s, f, fg);
}
static int pill_w(const char *s, const wbc_font_t *f) { return text_w(s, f) + 24; }

/* ------------------------------------------------------------------ formatting (no float printf needed) */
static void fmt_fixed(char *b, size_t n, float v, int dec, const char *suffix)
{
  int neg = v < 0; if (neg) v = -v;
  uint32_t scale = dec <= 0 ? 1U : dec == 1 ? 10U : dec == 2 ? 100U : dec == 3 ? 1000U : 10000U;
  uint32_t q = (uint32_t)(v * (float)scale + 0.5f);
  if (dec == 0) snprintf(b, n, "%s%lu%s", neg ? "-" : "", (unsigned long)q, suffix);
  else snprintf(b, n, "%s%lu.%0*lu%s", neg ? "-" : "", (unsigned long)(q / scale), dec, (unsigned long)(q % scale), suffix);
}
static void fmt_us_ms(char *b, size_t n, uint32_t us, const char *suffix) { fmt_fixed(b, n, us / 1000.0f, us >= 100000U ? 1 : 2, suffix); }
static void fmt_int(char *b, size_t n, uint32_t v, const char *suffix)
{
  if (v >= 1000U) snprintf(b, n, "%lu,%03lu%s", (unsigned long)(v / 1000U), (unsigned long)(v % 1000U), suffix);
  else snprintf(b, n, "%lu%s", (unsigned long)v, suffix);
}

/* ------------------------------------------------------------------ frame: header + navigation */
static void draw_header(const char *right_tag, uint16_t tag_fg, uint16_t tag_bg)
{
  fill(0, 0, SCR_W, HDR_H, C_WHITE);
  hline(0, HDR_H - 1, SCR_W, C_BORDER);
  rrect(20, 16, 24, 24, 7, C_BLUE);                     /* mark */
  fill(29, 21, 6, 14, C_WHITE); fill(25, 25, 14, 6, C_WHITE);
  text(54, 15, "WBC AI Monitor", &F_TITLE, C_NAVY);
  text(54 + text_w("WBC AI Monitor", &F_TITLE) + 12, 21, "STM32N6570-DK  -  int8 NPU", &F_SMALL, C_MUTED);
  if (right_tag) pill(SCR_W - 20 - pill_w(right_tag, &F_SMALL), 16, right_tag, &F_SMALL, tag_fg, tag_bg);
}

static void draw_nav(int active)
{
  fill(0, NAV_Y, SCR_W, NAV_H, C_WHITE);
  hline(0, NAV_Y, SCR_W, C_BORDER);
  const int tw = SCR_W / N_SCREENS;
  for (int i = 0; i < N_SCREENS; i++)
  {
    int x = i * tw;
    uint16_t col = (i == active) ? C_BLUE : C_MUTED;
    if (i == active)
    {
      rrect(x + 10, NAV_Y + 8, tw - 20, NAV_H - 16, 12, C_BLUE_T);
      fill(x + tw / 2 - 18, NAV_Y + 1, 36, 3, C_BLUE);
    }
    text_c(x, tw, NAV_Y + 22, SCREEN_NAMES[i], &F_LABEL, col);
  }
}

static void content_bg(void) { fill(0, HDR_H, SCR_W, NAV_Y - HDR_H, C_BG); }

/* source line under every benchmark screen */
static void bench_note(int y)
{
  char b[160], n[16];
  fmt_int(n, sizeof n, (uint32_t)WBC_BENCH[0].cells, "");
  snprintf(b, sizeof b, "Recorded board benchmark: %s development PBC cells over USB1, %s. Not the live session.",
           n, WBC_BENCH_DATE);
  text(20, y, b, &F_SMALL, C_MUTED);
}

/* horizontal bar pair for one measure: v[0] Source, v[1] TTA8+LAME, axis 0..vmax with ticks */
static void bar_pair(int x, int y, int w, const char *title, const float *v, float vmax, int ticks, int dec,
                     const char *unit)
{
  char b[40];
  text(x, y, title, &F_LABEL, C_NAVY);
  const int lx = x, bx = x + 112, bw = w - 112 - 70, top = y + 40;
  for (int t = 0; t <= ticks; t++)                     /* grid */
  {
    int gx = bx + (int)((float)bw * t / ticks + 0.5f);
    fill(gx, top - 6, 1, 2 * 44 + 4, C_GRID);
    fmt_fixed(b, sizeof b, vmax * t / ticks, dec > 0 && vmax < 2.0f ? 1 : 0, "");
    text_c(gx - 20, 40, top + 2 * 44 + 2, b, &F_SMALL, C_FAINT);
  }
  for (int m = 0; m < 2; m++)
  {
    int by = top + m * 44;
    text(lx, by + 6, METHOD_NAME[m], &F_BODY, C_NAVY);
    int fw = (int)((float)bw * (v[m] / vmax) + 0.5f);
    if (fw > bw) fw = bw;
    if (fw < 4) fw = 4;
    rrect(bx, by + 2, fw, 26, 6, METHOD_COL[m]);
    fmt_fixed(b, sizeof b, v[m], dec, unit);
    text(bx + fw + 8, by + 6, b, &F_LABEL, C_NAVY);
  }
}

/* narrow cards: method name above each bar, value at the bar end, no axis (values are printed) */
static void bar_pair_compact(int x, int y, int w, const char *title, const float *v, int dec, const char *unit)
{
  char b[40];
  text(x, y, title, &F_LABEL, C_NAVY);
  float vmax = v[0] > v[1] ? v[0] : v[1];
  const int bw = w - 84;
  for (int m = 0; m < 2; m++)
  {
    int by = y + 34 + m * 56;
    text(x, by, METHOD_NAME[m], &F_SMALL, C_MUTED);
    int fw = vmax > 0 ? (int)((float)bw * v[m] / vmax + 0.5f) : 0;
    if (fw < 6) fw = 6;
    rrect(x, by + 20, bw, 20, 6, C_GRID);
    rrect(x, by + 20, fw, 20, 6, METHOD_COL[m]);
    fmt_fixed(b, sizeof b, v[m], dec, unit);
    text(x + bw + 8, by + 20, b, &F_LABEL, C_NAVY);
  }
}

/* ------------------------------------------------------------------ screen 1: live */
static void prob_rows(int x, int y, int w, const float *p, int top, uint16_t col)
{
  char b[16];
  for (int i = 0; i < WBC_N_CLASSES; i++)
  {
    int ry = y + i * 19;
    text(x, ry, WBC_CLASS_NAMES[i], &F_SMALL, i == top ? C_NAVY : C_MUTED);
    int bx = x + 84, bw = w - 84 - 48;
    rrect(bx, ry + 4, bw, 8, 4, C_GRID);
    int fw = (int)(p[i] * bw + 0.5f);
    if (fw >= 2) rrect(bx, ry + 4, fw, 8, 4, i == top ? col : C_FAINT);
    fmt_fixed(b, sizeof b, p[i] * 100.0f, 1, "%");
    text_r(x + w, ry, b, &F_SMALL, i == top ? C_NAVY : C_MUTED);
  }
}

static void method_card(int x, int y, int w, int h, int m, const wbc_live_t *L)
{
  char b[32];
  card(x, y, w, h);
  rrect(x + 16, y + 18, 10, 10, 5, METHOD_COL[m]);
  text(x + 32, y + 13, METHOD_NAME[m], &F_LABEL, C_NAVY);
  text_r(x + w - 16, y + 16, m == 0 ? "1 view" : "8 views", &F_SMALL, C_MUTED);
  if (!L->have_cell)
  {
    text(x + 16, y + 60, "Waiting for a cell", &F_BODY, C_MUTED);
    return;
  }
  text(x + 16, y + 40, WBC_CLASS_NAMES[L->top[m]], &F_BIG, C_NAVY);
  text(x + 16, y + 80, "confidence", &F_SMALL, C_MUTED);
  fmt_fixed(b, sizeof b, L->p[m][L->top[m]] * 100.0f, 1, " %");
  text(x + 16, y + 92, b, &F_HUGE, METHOD_COL[m]);
  prob_rows(x + 16, y + 150, w - 32, L->p[m], L->top[m], METHOD_COL[m]);
}

static void draw_cell_image(const uint8_t *hwc, int x, int y)       /* 128x128 -> 256x256 */
{
  for (int r = 0; r < WBC_IMG_H; r++)
  {
    volatile uint16_t *p0 = FB + (y + 2 * r) * SCR_W + x, *p1 = p0 + SCR_W;
    const uint8_t *s = hwc + r * WBC_IMG_W * 3;
    for (int c = 0; c < WBC_IMG_W; c++)
    {
      uint16_t v = RGB565(s[3 * c], s[3 * c + 1], s[3 * c + 2]);
      p0[2 * c] = v; p0[2 * c + 1] = v; p1[2 * c] = v; p1[2 * c + 1] = v;
    }
  }
}

#define LIVE_IMG_X 32
#define LIVE_IMG_Y 104
static void draw_live_image_card(const wbc_live_t *L, const uint8_t *img)
{
  char b[40];
  card(16, 68, 288, 336);
  text(32, 80, "Input cell", &F_LABEL, C_NAVY);
  if (L->have_cell) { fmt_int(b, sizeof b, L->n, ""); char c[48]; snprintf(c, sizeof c, "cell %s", b); text_r(288, 84, c, &F_SMALL, C_MUTED); }
  if (img) draw_cell_image(img, LIVE_IMG_X, LIVE_IMG_Y);
  else
  {
    rrect(LIVE_IMG_X, LIVE_IMG_Y, 256, 256, 8, C_BG);
    text_c(LIVE_IMG_X, 256, LIVE_IMG_Y + 110, "No cell yet", &F_BODY, C_MUTED);
    text_c(LIVE_IMG_X, 256, LIVE_IMG_Y + 132, "send cells from the laptop", &F_SMALL, C_FAINT);
  }
  text(32, 370, "128 x 128 px, original colours", &F_SMALL, C_MUTED);
}

static void draw_live_results(const wbc_live_t *L)
{
  char b[40];
  method_card(316, 68, 226, 252, 0, L);
  method_card(558, 68, 226, 252, 1, L);
  card(316, 330, 468, 74);
  if (!L->have_cell)
  {
    text(332, 356, "Times appear after the first cell.", &F_BODY, C_MUTED);
    return;
  }
  int agree = L->top[0] == L->top[1];
  pill(330, 342, agree ? "Methods agree" : "Methods disagree", &F_BODY, agree ? C_GREEN : C_AMBER,
       agree ? C_GREEN_T : C_AMBER_T);
  text(332, 378, "board time, this cell", &F_SMALL, C_MUTED);
  const char *lab[3] = { "NPU, Source", "NPU, 8 views", "Board total" };
  uint32_t us[3] = { L->npu_src_us, L->npu_all_us, L->board_us };
  for (int i = 0; i < 3; i++)
  {
    int cx = 502 + i * 94;
    text(cx, 342, lab[i], &F_SMALL, C_MUTED);
    fmt_us_ms(b, sizeof b, us[i], "");
    int ex = text(cx, 360, b, &F_TITLE, i == 1 ? C_TEAL : (i == 0 ? C_BLUE : C_NAVY));
    text(ex + 3, 368, "ms", &F_SMALL, C_MUTED);
  }
}

static void screen_live(const wbc_live_t *L, const uint8_t *img)
{
  char tag[48], n[24];
  fmt_int(n, sizeof n, L->n, "");
  snprintf(tag, sizeof tag, "Live  -  %s cells", n);
  draw_header(tag, C_GREEN, C_GREEN_T);
  content_bg();
  draw_live_image_card(L, img);
  draw_live_results(L);
}

/* ------------------------------------------------------------------ screen 2: performance (benchmark) */
static void screen_perf(void)
{
  char b[140], t1[24], t2[24];
  draw_header("Benchmark  -  2,000 cells", C_BLUE, C_BLUE_T);
  content_bg();
  float acc[2] = { WBC_BENCH[0].acc * 100.0f, WBC_BENCH[1].acc * 100.0f };
  float f1[2] = { WBC_BENCH[0].macro_f1, WBC_BENCH[1].macro_f1 };
  card(16, 68, 376, 190);
  bar_pair(32, 82, 344, "Accuracy", acc, 100.0f, 4, 1, " %");
  card(408, 68, 376, 190);
  bar_pair(424, 82, 344, "Macro-F1", f1, 1.0f, 4, 3, "");
  card(16, 270, 768, 120);
  const int cx[6] = { 32, 196, 300, 404, 516, 628 };
  const char *hd[6] = { "Method", "Accuracy", "Macro-F1", "NPU / cell", "Time / cell", "Same as emulation" };
  for (int i = 0; i < 6; i++) text(cx[i], 282, hd[i], &F_SMALL, C_MUTED);
  hline(32, 302, 736, C_BORDER);
  for (int m = 0; m < 2; m++)
  {
    int y = 310 + m * 28;
    const wbc_bench_t *B = &WBC_BENCH[m];
    rrect(cx[0], y + 5, 10, 10, 5, METHOD_COL[m]);
    text(cx[0] + 16, y, METHOD_NAME[m], &F_LABEL, C_NAVY);
    fmt_fixed(b, sizeof b, B->acc * 100.0f, 2, " %"); text(cx[1], y, b, &F_LABEL, C_NAVY);
    fmt_fixed(b, sizeof b, B->macro_f1, 4, ""); text(cx[2], y, b, &F_LABEL, C_NAVY);
    fmt_fixed(b, sizeof b, B->net_ms, 2, " ms"); text(cx[3], y, b, &F_LABEL, C_NAVY);
    fmt_fixed(b, sizeof b, B->cell_ms, 1, " ms"); text(cx[4], y, b, &F_LABEL, C_NAVY);
    fmt_fixed(b, sizeof b, B->agree_emu * 100.0f, 1, " %"); text(cx[5], y, b, &F_LABEL, C_NAVY);
  }
  /* trade-off, computed from the two rows */
  fmt_fixed(t1, sizeof t1, (WBC_BENCH[1].acc - WBC_BENCH[0].acc) * 100.0f, 2, " points");
  fmt_fixed(t2, sizeof t2, WBC_BENCH[1].cell_ms / WBC_BENCH[0].cell_ms, 1, "x");
  snprintf(b, sizeof b, "Trade-off: TTA8 + LAME gains %s of accuracy and costs %s the time per cell.", t1, t2);
  rrect(32, 366, 736, 20, 6, C_TEAL_T);
  text(40, 368, b, &F_SMALL, C_TEAL);
  bench_note(396);
}

/* ------------------------------------------------------------------ screen 3: speed */
static void stat_tile(int x, int y, const char *label, const char *val, const char *unit, uint16_t col)
{
  text(x, y, label, &F_SMALL, C_MUTED);
  int ex = text(x, y + 18, val, &F_BIG, col);
  if (unit && *unit) text(ex + 4, y + 32, unit, &F_SMALL, C_MUTED);
}

static void screen_speed(const wbc_live_t *L)
{
  char b[48];
  draw_header("Benchmark + live", C_BLUE, C_BLUE_T);
  content_bg();
  float net[2] = { WBC_BENCH[0].net_ms, WBC_BENCH[1].net_ms };
  float cell[2] = { WBC_BENCH[0].cell_ms, WBC_BENCH[1].cell_ms };
  float cps[2] = { 1000.0f / WBC_BENCH[0].cell_ms, 1000.0f / WBC_BENCH[1].cell_ms };
  float nmax = net[1] > net[0] ? net[1] : net[0], cmax = cell[1] > cell[0] ? cell[1] : cell[0];
  (void)nmax; (void)cmax;
  card(16, 68, 248, 178);  bar_pair_compact(32, 80, 216, "NPU time per cell", net, 1, " ms");
  card(276, 68, 248, 178); bar_pair_compact(292, 80, 216, "Total time per cell", cell, 0, " ms");
  card(536, 68, 248, 178); bar_pair_compact(552, 80, 216, "Cells per second", cps, 1, "");
  text(20, 252, "Benchmark: laptop-to-board over USB1, per cell, including the transfer.", &F_SMALL, C_MUTED);
  card(16, 274, 768, 130);
  text(32, 286, "Live session on this board", &F_LABEL, C_NAVY);
  text_r(768, 290, "board-side only, without the USB transfer", &F_SMALL, C_MUTED);
  if (L->n == 0)
  {
    text(32, 330, "No cells yet in this session.", &F_BODY, C_MUTED);
    return;
  }
  fmt_int(b, sizeof b, L->n, ""); stat_tile(32, 318, "Cells", b, "", C_NAVY);
  fmt_us_ms(b, sizeof b, (uint32_t)(L->sum_npu_src_us / L->n), ""); stat_tile(170, 318, "NPU, Source", b, "ms", C_BLUE);
  fmt_us_ms(b, sizeof b, (uint32_t)(L->sum_npu_all_us / L->n), ""); stat_tile(320, 318, "NPU, 8 views", b, "ms", C_TEAL);
  uint32_t bt = (uint32_t)(L->sum_board_us / L->n);
  fmt_us_ms(b, sizeof b, bt, ""); stat_tile(470, 318, "Board total / cell", b, "ms", C_NAVY);
  fmt_fixed(b, sizeof b, bt ? 1e6f / (float)bt : 0.0f, 1, ""); stat_tile(640, 318, "Board cells / s", b, "", C_NAVY);
  text(32, 378, "Averages since start-up. Board total = colour norm. + 8 NPU runs + views + LAME.", &F_SMALL, C_MUTED);
}

/* ------------------------------------------------------------------ screen 4: confusion matrices */
static const char *const CLS_ABBR[WBC_N_CLASSES] = { "Neu", "Lym", "Mon", "Eos", "Bas" };

static void conf_matrix(int x, int y, int m)
{
  char b[64];
  const wbc_bench_t *B = &WBC_BENCH[m];
  card(x, y, 376, 336);
  rrect(x + 16, y + 18, 10, 10, 5, METHOD_COL[m]);
  text(x + 32, y + 13, METHOD_NAME[m], &F_LABEL, C_NAVY);
  text_r(x + 360, y + 16, "rows true, columns predicted", &F_SMALL, C_MUTED);
  const int gx = x + 60, gy = y + 66, cw = 58, ch = 44;
  for (int c = 0; c < WBC_N_CLASSES; c++) text_c(gx + c * cw, cw, y + 44, CLS_ABBR[c], &F_SMALL, C_MUTED);
  for (int r = 0; r < WBC_N_CLASSES; r++)
  {
    int tot = 0;
    for (int c = 0; c < WBC_N_CLASSES; c++) tot += B->cm[r][c];
    text(x + 18, gy + r * ch + 13, CLS_ABBR[r], &F_SMALL, r == 4 ? C_AMBER : C_MUTED);
    for (int c = 0; c < WBC_N_CLASSES; c++)
    {
      float f = tot ? (float)B->cm[r][c] / (float)tot : 0.0f;
      uint16_t bg = mix565(C_WHITE, METHOD_COL[m], (unsigned)(f * 230.0f + (B->cm[r][c] ? 12.0f : 0.0f)));
      rrect(gx + c * cw + 2, gy + r * ch + 2, cw - 4, ch - 4, 6, bg);
      snprintf(b, sizeof b, "%d", B->cm[r][c]);
      text_c(gx + c * cw, cw, gy + r * ch + 13, b, &F_BODY, f > 0.5f ? C_WHITE : C_NAVY);
    }
  }
  /* basophil row outline */
  int oy = gy + 4 * ch;
  fill(gx, oy, 5 * cw, 2, C_AMBER); fill(gx, oy + ch - 2, 5 * cw, 2, C_AMBER);
  fill(gx, oy, 2, ch, C_AMBER); fill(gx + 5 * cw - 2, oy, 2, ch, C_AMBER);
  int bt = 0;
  for (int c = 0; c < WBC_N_CLASSES; c++) bt += B->cm[4][c];
  char pc[16];
  fmt_fixed(pc, sizeof pc, bt ? 100.0f * B->cm[4][4] / bt : 0.0f, 1, " %");
  snprintf(b, sizeof b, "Basophil: %d of %d correct (%s)", B->cm[4][4], bt, pc);
  rrect(x + 16, y + 296, 344, 26, 8, C_AMBER_T);
  text(x + 26, y + 300, b, &F_BODY, C_AMBER);
}

static void screen_conf(void)
{
  draw_header("Benchmark  -  2,000 cells", C_BLUE, C_BLUE_T);
  content_bg();
  conf_matrix(16, 64, 0);
  conf_matrix(408, 64, 1);
}

/* ------------------------------------------------------------------ screen 5: class distribution */
static void screen_dist(const wbc_live_t *L)
{
  char b[48];
  draw_header("Benchmark + live", C_BLUE, C_BLUE_T);
  content_bg();
  card(16, 68, 500, 316);
  text(32, 80, "Cells per class, benchmark", &F_LABEL, C_NAVY);
  /* legend */
  const uint16_t lc[3] = { C_FAINT, C_BLUE, C_TEAL };
  const char *ln[3] = { "True", "Source", "TTA8 + LAME" };
  int lx = 32;
  for (int i = 0; i < 3; i++) { rrect(lx, 110, 10, 10, 3, lc[i]); lx = text(lx + 14, 106, ln[i], &F_SMALL, C_MUTED) + 16; }
  int truth[WBC_N_CLASSES] = {0}, pred[2][WBC_N_CLASSES] = {{0}}, vmax = 1;
  for (int r = 0; r < WBC_N_CLASSES; r++)
    for (int c = 0; c < WBC_N_CLASSES; c++)
    {
      truth[r] += WBC_BENCH[0].cm[r][c];
      pred[0][c] += WBC_BENCH[0].cm[r][c];
      pred[1][c] += WBC_BENCH[1].cm[r][c];
    }
  for (int c = 0; c < WBC_N_CLASSES; c++)
  {
    if (truth[c] > vmax) vmax = truth[c];
    if (pred[0][c] > vmax) vmax = pred[0][c];
    if (pred[1][c] > vmax) vmax = pred[1][c];
  }
  const int bx = 130, bw = 316;
  for (int c = 0; c < WBC_N_CLASSES; c++)
  {
    int y = 132 + c * 49;
    text(32, y + 12, WBC_CLASS_NAMES[c], &F_BODY, C_NAVY);
    int v[3] = { truth[c], pred[0][c], pred[1][c] };
    for (int i = 0; i < 3; i++)
    {
      int fw = v[i] * bw / vmax;
      if (fw < 2) fw = 2;
      rrect(bx, y + i * 15, fw, 12, 4, lc[i]);
      snprintf(b, sizeof b, "%d", v[i]);
      text(bx + fw + 6, y + i * 15 - 2, b, &F_SMALL, C_NAVY);
    }
  }
  card(528, 68, 256, 316);
  text(544, 80, "Live session", &F_LABEL, C_NAVY);
  fmt_int(b, sizeof b, L->n, "");
  text(544, 104, b, &F_HUGE, C_NAVY);
  text(544, 154, "cells classified on this board", &F_SMALL, C_MUTED);
  text(640, 180, "Source", &F_SMALL, C_BLUE);
  text(704, 180, "TTA8+L", &F_SMALL, C_TEAL);
  for (int c = 0; c < WBC_N_CLASSES; c++)
  {
    int y = 202 + c * 30;
    hline(544, y - 6, 224, C_GRID);
    text(544, y, WBC_CLASS_NAMES[c], &F_BODY, C_NAVY);
    snprintf(b, sizeof b, "%lu", (unsigned long)L->cnt[0][c]); text(640, y, b, &F_LABEL, C_NAVY);
    snprintf(b, sizeof b, "%lu", (unsigned long)L->cnt[1][c]); text(704, y, b, &F_LABEL, C_NAVY);
  }
  if (L->n)
  {
    char pc[16];
    fmt_fixed(pc, sizeof pc, 100.0f * L->agree / L->n, 1, " %");
    snprintf(b, sizeof b, "Methods agree on %s", pc);
    text(544, 356, b, &F_SMALL, C_MUTED);
  }
  bench_note(392);
}

/* ------------------------------------------------------------------ screen 6: hardware */
static void hw_tile(int x, int y, int w, int h, const char *title)
{
  card(x, y, w, h);
  text(x + 16, y + 12, title, &F_LABEL, C_NAVY);
}
static void kv(int x, int y, int w, const char *k, const char *v)
{
  text(x, y, k, &F_SMALL, C_MUTED);
  text_r(x + w, y, v, &F_SMALL, C_NAVY);
}

static void screen_hw(const wbc_live_t *L)
{
  char b[48], c[48];
  draw_header("Measured on this board", C_GREEN, C_GREEN_T);
  content_bg();
  /* NPU */
  hw_tile(16, 68, 248, 160, "NPU execution");
  if (L->n)
  {
    fmt_us_ms(b, sizeof b, L->npu_src_us, ""); stat_tile(32, 108, "last run (one view)", b, "ms", C_BLUE);
    fmt_us_ms(b, sizeof b, (uint32_t)(L->sum_npu_src_us / L->n), " ms"); kv(32, 168, 216, "mean", b);
    fmt_us_ms(b, sizeof b, L->min_npu_src_us, ""); fmt_us_ms(c, sizeof c, L->max_npu_src_us, " ms");
    char r[100]; snprintf(r, sizeof r, "%s - %s", b, c); kv(32, 186, 216, "min - max", r);
    fmt_int(b, sizeof b, L->n * 8U, ""); kv(32, 204, 216, "runs since start-up", b);
  }
  else text(32, 110, "No inference yet", &F_BODY, C_MUTED);
  /* per-cell breakdown */
  hw_tile(276, 68, 248, 160, "Last cell on the board");
  if (L->n)
  {
    fmt_us_ms(b, sizeof b, L->pre_us, " ms"); kv(292, 112, 216, "colour norm. (M55)", b);
    fmt_us_ms(b, sizeof b, L->npu_all_us, " ms"); kv(292, 130, 216, "8 NPU runs", b);
    fmt_us_ms(b, sizeof b, L->views_us, " ms"); kv(292, 148, 216, "8 views (M55)", b);
    fmt_us_ms(b, sizeof b, L->lame_us, " ms"); kv(292, 166, 216, "average + LAME (M55)", b);
    fmt_us_ms(b, sizeof b, L->board_us, " ms"); kv(292, 184, 216, "board total", b);
    fmt_us_ms(b, sizeof b, L->draw_us, " ms"); kv(292, 204, 216, "drawing (previous cell)", b);
  }
  else text(292, 110, "No cell yet", &F_BODY, C_MUTED);
  /* load */
  hw_tile(536, 68, 248, 160, "Load since first cell");
  uint32_t wall_ms = L->t_now_ms - L->t_first_ms;
  if (L->n > 1 && wall_ms > 0)
  {
    float npu = (float)L->sum_npu_busy_us / 10.0f / (float)wall_ms, m55 = (float)L->sum_m55_us / 10.0f / (float)wall_ms;
    if (npu > 100.0f) npu = 100.0f;
    if (m55 > 100.0f) m55 = 100.0f;
    fmt_fixed(b, sizeof b, npu, 1, " %"); stat_tile(552, 108, "NPU busy", b, "", C_TEAL);
    fmt_fixed(b, sizeof b, m55, 1, " %"); stat_tile(672, 108, "M55 compute", b, "", C_BLUE);
    text(552, 170, "share of wall time; the rest is", &F_SMALL, C_MUTED);
    text(552, 186, "waiting for the next cell", &F_SMALL, C_MUTED);
    text(552, 202, "and drawing", &F_SMALL, C_MUTED);
  }
  else text(552, 110, "Needs two cells", &F_BODY, C_MUTED);
  /* memory */
  hw_tile(16, 240, 372, 164, "Memory");
  fmt_int(b, sizeof b, (L->ram_static + 1023U) / 1024U, " KiB"); fmt_int(c, sizeof c, L->ram_total / 1024U, " KiB");
  char r[100]; snprintf(r, sizeof r, "%s of %s", b, c);
  kv(32, 284, 340, "firmware RAM, static (AXISRAM1)", r);
  if (L->ram_total) { rrect(32, 304, 340, 8, 4, C_GRID); rrect(32, 304, (int)(340.0f * L->ram_static / L->ram_total) + 2, 8, 4, C_BLUE); }
  kv(32, 318, 340, "frame buffer (PSRAM, RGB565)", "750 KiB");
  fmt_int(b, sizeof b, (L->lame_ring_bytes + 1023U) / 1024U, " KiB"); kv(32, 336, 340, "LAME memory, 65 cells (PSRAM)", b);
  if (WBC_WEIGHTS_BYTES) { fmt_fixed(b, sizeof b, WBC_WEIGHTS_BYTES / 1048576.0f, 2, " MiB"); kv(32, 354, 340, "model weights (xSPI2 flash)", b); }
  if (WBC_ACTIV_BYTES) { fmt_int(b, sizeof b, (uint32_t)(WBC_ACTIV_BYTES / 1024U), " KiB"); kv(32, 372, 340, "activations (NPU RAM)", b); }
  /* system */
  hw_tile(400, 240, 384, 164, "System");
  fmt_int(b, sizeof b, L->cpu_hz / 1000000U, " MHz"); kv(416, 284, 352, "Cortex-M55 clock", b);
  kv(416, 302, 352, "NPU", L->npu_ok ? "running, last run OK" : "last run reported an error");
  kv(416, 320, 352, "Link to laptop", L->usb_link ? "USB1 (CDC)" : "ST-LINK UART");
  kv(416, 338, 352, "Touch panel", L->touch_ok ? "detected" : "not detected (USER1 button)");
  kv(416, 356, 352, "TTA8 + LAME", "on the M55");
  uint32_t up = L->t_now_ms / 1000U;
  snprintf(b, sizeof b, "%lu min %02lu s", (unsigned long)(up / 60U), (unsigned long)(up % 60U)); kv(416, 374, 352, "uptime", b);
}

/* ------------------------------------------------------------------ dispatcher */
static void draw_screen(int s, const wbc_live_t *L, const uint8_t *img)
{
  switch (s)
  {
  case SCR_LIVE:  screen_live(L, img); break;
  case SCR_PERF:  screen_perf(); break;
  case SCR_SPEED: screen_speed(L); break;
  case SCR_CONF:  screen_conf(); break;
  case SCR_DIST:  screen_dist(L); break;
  default:        screen_hw(L); break;
  }
  draw_nav(s);
}
#endif
