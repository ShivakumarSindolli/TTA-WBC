/* UBUNTU LAPTOP (gcc): render the six dashboard screens with the firmware's own drawing code into PPM images.
 *   gcc -O2 -I <dir with wbc_dash_params.h> -I firmware/wbc_dash tests/dash_preview.c -lm -o /tmp/dash_preview
 *   /tmp/dash_preview [cell.rgb (128x128x3)] [out prefix]
 * The live values in the preview are an example, labelled as such in the file names. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
static uint16_t fb_mem[800 * 480];
#define FB ((volatile uint16_t *)fb_mem)
#include "wbc_dash_params.h"
#include "wbc_dash_ui.h"

static void save(const char *fn)
{
  FILE *f = fopen(fn, "wb");
  fprintf(f, "P6\n800 480\n255\n");
  for (int i = 0; i < 800 * 480; i++)
  {
    uint16_t v = fb_mem[i];
    unsigned char rgb[3] = { (unsigned char)(((v >> 11) & 31) * 255 / 31), (unsigned char)(((v >> 5) & 63) * 255 / 63),
                             (unsigned char)((v & 31) * 255 / 31) };
    fwrite(rgb, 1, 3, f);
  }
  fclose(f);
}

int main(int argc, char **argv)
{
  static uint8_t img[128 * 128 * 3];
  const char *pre = argc > 2 ? argv[2] : "/tmp/dash";
  int have = 0;
  if (argc > 1) { FILE *f = fopen(argv[1], "rb"); if (f) { have = fread(img, 1, sizeof img, f) == sizeof img; fclose(f); } }
  wbc_live_t L = {0};
  L.n = 37; L.have_cell = 1; L.top[0] = 2; L.top[1] = 4;
  float p0[5] = {0.02f, 0.31f, 0.55f, 0.01f, 0.11f}, p1[5] = {0.01f, 0.20f, 0.33f, 0.01f, 0.45f};
  for (int i = 0; i < 5; i++) { L.p[0][i] = p0[i]; L.p[1][i] = p1[i]; }
  L.npu_src_us = 11840; L.npu_all_us = 94650; L.pre_us = 1750; L.views_us = 2100; L.lame_us = 900; L.board_us = 101300; L.draw_us = 18000;
  L.sum_npu_src_us = 37ULL * 11840; L.sum_npu_all_us = 37ULL * 94650; L.sum_board_us = 37ULL * 101300;
  L.sum_npu_busy_us = 37ULL * 94650; L.sum_m55_us = 37ULL * 22000; L.min_npu_src_us = 11820; L.max_npu_src_us = 11860;
  L.agree = 31; L.t_first_ms = 1000; L.t_now_ms = 1000 + 37 * 450;
  uint32_t c0[5] = {10, 8, 9, 7, 3}, c1[5] = {10, 7, 10, 8, 2};
  for (int i = 0; i < 5; i++) { L.cnt[0][i] = c0[i]; L.cnt[1][i] = c1[i]; }
  L.npu_ok = 1; L.lcd_ok = 1; L.touch_ok = 1; L.usb_link = 1; L.cpu_hz = 800000000U; L.ram_static = 412000; L.ram_total = 1048576;
  L.lame_ring_bytes = 65 * 1280 * 2 + 65 * 65 * 8;
  char fn[256];
  for (int s = 0; s < N_SCREENS; s++)
  {
    draw_screen(s, &L, have ? img : NULL);
    snprintf(fn, sizeof fn, "%s_%d_%s_example.ppm", pre, s + 1, SCREEN_NAMES[s]);
    save(fn);
  }
  wbc_live_t E = {0}; E.cpu_hz = 800000000U; E.ram_total = 1048576; E.ram_static = 412000; E.npu_ok = 1;
  draw_screen(SCR_LIVE, &E, NULL);
  snprintf(fn, sizeof fn, "%s_0_start.ppm", pre); save(fn);
  return 0;
}
