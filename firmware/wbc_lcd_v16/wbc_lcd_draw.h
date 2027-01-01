/**
 * wbc_lcd_draw.h - screen layout and drawing for the WBC LCD demo (CPU only, RGB565 800x480).
 * Included by wbc_lcd.c (board) and by tests/lcd_preview.c (laptop preview image), so the preview is the same code.
 * The includer defines FB (pointer to the frame buffer) and provides fonts.h and wbc_lcd_params.h.
 */
#ifndef WBC_LCD_DRAW_H
#define WBC_LCD_DRAW_H
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "fonts.h"
#include "wbc_lcd_params.h"

/* ------------------------------------------------------------------ layout */
#define SCR_W            800
#define SCR_H            480
#define IMG_SCALE        3
#define IMG_X            24
#define IMG_Y            64
#define IMG_PIX          (WBC_IMG_W * IMG_SCALE)          /* 384 */
#define PANEL_X          440
#define PANEL_W          (SCR_W - PANEL_X - 16)

#define RGB565(r, g, b)  ((uint16_t)((((r) & 0xF8) << 8) | (((g) & 0xFC) << 3) | ((b) >> 3)))
#define C_BG             RGB565(14, 18, 28)
#define C_HEADER         RGB565(3, 35, 77)
#define C_PANEL          RGB565(26, 32, 46)
#define C_TEXT           RGB565(235, 238, 245)
#define C_MUTED          RGB565(150, 160, 180)
#define C_BARBG          RGB565(55, 62, 80)
#define C_FRAME          RGB565(120, 130, 150)
#define C_WARN           RGB565(255, 196, 0)

static const uint16_t CLASS_COLOUR[WBC_N_CLASSES] = {
  RGB565(240, 152, 56),   /* neutrophil */
  RGB565(88, 166, 255),   /* lymphocyte */
  RGB565(120, 200, 100),  /* monocyte   */
  RGB565(240, 84, 80),    /* eosinophil */
  RGB565(176, 124, 236),  /* basophil   */
};

/* ------------------------------------------------------------------ drawing (CPU only, no DMA2D) */
static void fill(int x, int y, int w, int h, uint16_t c)
{
  if (x < 0) { w += x; x = 0; }
  if (y < 0) { h += y; y = 0; }
  if (x + w > SCR_W) w = SCR_W - x;
  if (y + h > SCR_H) h = SCR_H - y;
  for (int j = 0; j < h; j++)
  {
    volatile uint16_t *p = FB + (y + j) * SCR_W + x;
    for (int i = 0; i < w; i++) p[i] = c;
  }
}

/* opaque text with integer scaling; ST font tables: one row = (Width+7)/8 bytes, MSB first */
static int text(int x, int y, const char *s, const sFONT *f, int sc, uint16_t fg, uint16_t bg)
{
  const int bpr = (f->Width + 7) / 8;
  for (; *s; s++)
  {
    char ch = (*s < ' ' || *s > '~') ? '?' : *s;
    const uint8_t *g = f->table + (ch - ' ') * f->Height * bpr;
    if (x + f->Width * sc > SCR_W) break;
    for (int r = 0; r < f->Height; r++)
    {
      for (int c = 0; c < f->Width; c++)
      {
        uint16_t col = ((g[r * bpr + c / 8] >> (7 - (c % 8))) & 1) ? fg : bg;
        for (int dy = 0; dy < sc; dy++)
        {
          volatile uint16_t *p = FB + (y + r * sc + dy) * SCR_W + x + c * sc;
          for (int dx = 0; dx < sc; dx++) p[dx] = col;
        }
      }
    }
    x += f->Width * sc;
  }
  return x;
}

static void text_centered(int x, int w, int y, const char *s, const sFONT *f, int sc, uint16_t fg, uint16_t bg)
{
  int tw = (int)strlen(s) * f->Width * sc;
  text(x + (w - tw) / 2, y, s, f, sc, fg, bg);
}

static void frame(int x, int y, int w, int h, int t, uint16_t c)
{
  fill(x - t, y - t, w + 2 * t, t, c);
  fill(x - t, y + h, w + 2 * t, t, c);
  fill(x - t, y, t, h, c);
  fill(x + w, y, t, h, c);
}

/* 128x128 HWC RGB888 -> 384x384 RGB565, nearest neighbour */
static void draw_cell(const uint8_t *hwc)
{
  static uint16_t line[IMG_PIX];
  for (int r = 0; r < WBC_IMG_H; r++)
  {
    const uint8_t *src = hwc + r * WBC_IMG_W * 3;
    for (int c = 0; c < WBC_IMG_W; c++)
    {
      uint16_t v = RGB565(src[3 * c], src[3 * c + 1], src[3 * c + 2]);
      for (int k = 0; k < IMG_SCALE; k++) line[c * IMG_SCALE + k] = v;
    }
    for (int k = 0; k < IMG_SCALE; k++)
    {
      volatile uint16_t *p = FB + (IMG_Y + r * IMG_SCALE + k) * SCR_W + IMG_X;
      for (int i = 0; i < IMG_PIX; i++) p[i] = line[i];
    }
  }
}

static void fmt_permille(char *b, size_t n, const char *pre, uint32_t pm, const char *post)
{
  snprintf(b, n, "%s%lu.%lu%s", pre, (unsigned long)(pm / 10U), (unsigned long)(pm % 10U), post);
}

static void draw_static(void)
{
  fill(0, 0, SCR_W, SCR_H, C_BG);
  fill(0, 0, SCR_W, 44, C_HEADER);
  text(16, 12, "WBC classification - STM32N6 NPU (int8)", &Font20, 1, C_TEXT, C_HEADER);
  frame(IMG_X, IMG_Y, IMG_PIX, IMG_PIX, 2, C_FRAME);
  fill(IMG_X, IMG_Y, IMG_PIX, IMG_PIX, C_PANEL);
  text(IMG_X, IMG_Y + IMG_PIX + 8, "Input cell 128x128 (original colours)", &Font16, 1, C_MUTED, C_BG);
  fill(PANEL_X - 8, IMG_Y - 2, PANEL_W + 16, IMG_PIX + 4, C_PANEL);
  text(PANEL_X, IMG_Y + 6, "Prediction", &Font16, 1, C_MUTED, C_PANEL);
  text(PANEL_X, IMG_Y + 202, "Class probabilities", &Font16, 1, C_MUTED, C_PANEL);
  text(SCR_W - 16 - 7 * (int)strlen("model " WBC_MODEL_TAG), 26, "model " WBC_MODEL_TAG, &Font12, 1, C_MUTED,
       C_HEADER);
}

static void draw_waiting(void)
{
  fill(IMG_X, IMG_Y, IMG_PIX, IMG_PIX, C_PANEL);
  text_centered(IMG_X, IMG_PIX, IMG_Y + IMG_PIX / 2 - 30, "Waiting for a cell", &Font20, 1, C_TEXT, C_PANEL);
  text_centered(IMG_X, IMG_PIX, IMG_Y + IMG_PIX / 2, "from the laptop (UART)", &Font16, 1, C_MUTED, C_PANEL);
}

static void draw_result(const float *p, int top, uint32_t npu_us, uint32_t pre_us, uint32_t n_cells)
{
  char b[64];
  /* class name, 2x Font24 (34 px per char; 10 chars fit) */
  fill(PANEL_X, IMG_Y + 30, PANEL_W, 52, C_PANEL);
  text(PANEL_X, IMG_Y + 32, WBC_CLASS_NAMES[top], &Font24, 2, CLASS_COLOUR[top], C_PANEL);
  /* confidence */
  fill(PANEL_X, IMG_Y + 96, PANEL_W, 26, C_PANEL);
  /* probability -> per mille -> percent with one decimal: 0.973 -> 973 -> "97.3 %" */
  fmt_permille(b, sizeof b, "Confidence ", (uint32_t)(p[top] * 1000.0f + 0.5f), " %");
  text(PANEL_X, IMG_Y + 98, b, &Font24, 1, C_TEXT, C_PANEL);
  /* NPU time */
  fill(PANEL_X, IMG_Y + 136, PANEL_W, 60, C_PANEL);
  snprintf(b, sizeof b, "NPU inference %lu.%02lu ms", (unsigned long)(npu_us / 1000U),
           (unsigned long)((npu_us % 1000U) / 10U));
  text(PANEL_X, IMG_Y + 138, b, &Font20, 1, C_TEXT, C_PANEL);
  snprintf(b, sizeof b, "M55 colour norm. %lu.%02lu ms", (unsigned long)(pre_us / 1000U),
           (unsigned long)((pre_us % 1000U) / 10U));
  text(PANEL_X, IMG_Y + 164, b, &Font16, 1, C_MUTED, C_PANEL);
  /* probability bars */
  for (int i = 0; i < WBC_N_CLASSES; i++)
  {
    int y = IMG_Y + 226 + i * 30;
    int bx = PANEL_X + 124, bw = 140;
    int fw = (int)(p[i] * bw + 0.5f);
    fill(PANEL_X, y, PANEL_W, 22, C_PANEL);
    text(PANEL_X, y + 3, WBC_CLASS_NAMES[i], &Font16, 1, i == top ? C_TEXT : C_MUTED, C_PANEL);
    fill(bx, y + 4, bw, 14, C_BARBG);
    fill(bx, y + 4, fw, 14, CLASS_COLOUR[i]);
    fmt_permille(b, sizeof b, "", (uint32_t)(p[i] * 1000.0f + 0.5f), "%");
    text(bx + bw + 8, y + 3, b, &Font16, 1, C_TEXT, C_PANEL);
  }
  /* counter */
  fill(PANEL_X, IMG_Y + IMG_PIX + 6, PANEL_W, 20, C_BG);
  snprintf(b, sizeof b, "cells classified: %lu", (unsigned long)n_cells);
  text(SCR_W - 16 - (int)strlen(b) * Font16.Width, IMG_Y + IMG_PIX + 8, b, &Font16, 1, C_MUTED, C_BG);
}
#endif
