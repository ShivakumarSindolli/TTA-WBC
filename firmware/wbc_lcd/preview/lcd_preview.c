/* Laptop preview of the LCD screen, built from the SAME drawing code as the firmware (wbc_lcd_draw.h).
 * usage: lcd_preview cell.rgb out.ppm top p0 p1 p2 p3 p4 npu_us pre_us n_cells   (cell.rgb = 128*128*3 bytes)
 * build: cc -O2 -I. -I<fonts dir> -I<dir of wbc_lcd_params.h> lcd_preview.c <fonts dir>/font{12,16,20,24}.c */
#include <stdint.h>
#include <stdlib.h>
static uint16_t fb_host[800 * 480];
#define FB fb_host
#include "../wbc_lcd_draw.h"

int main(int argc, char **argv)
{
  if (argc != 13) { fprintf(stderr, "bad arguments\n"); return 2; }
  static uint8_t cell[128 * 128 * 3];
  FILE *f = fopen(argv[1], "rb");
  if (!f || fread(cell, 1, sizeof cell, f) != sizeof cell) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
  fclose(f);
  float p[5];
  for (int i = 0; i < 5; i++) p[i] = (float)atof(argv[4 + i]);
  draw_static();
  draw_waiting();
  draw_cell(cell);
  draw_result(p, atoi(argv[3]), (uint32_t)atol(argv[9]), (uint32_t)atol(argv[10]), (uint32_t)atol(argv[11]));
  f = fopen(argv[2], "wb");
  fprintf(f, "P6\n800 480\n255\n");
  for (int i = 0; i < 800 * 480; i++)
  {
    uint16_t v = fb_host[i];
    uint8_t rgb[3] = { (uint8_t)((v >> 8) & 0xF8), (uint8_t)((v >> 3) & 0xFC), (uint8_t)((v << 3) & 0xF8) };
    fwrite(rgb, 1, 3, f);
  }
  fclose(f);
  (void)draw_waiting; (void)argv[12];
  return 0;
}
