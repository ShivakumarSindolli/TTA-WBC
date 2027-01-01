/* UBUNTU LAPTOP (gcc): run the board's TTA8 + LAME code (firmware/wbc_dash/wbc_tta.h) on recorded int8 network
 * outputs, for the parity test in scripts/wbc/dash/tta_port_check.py.
 * in : int32 n, int32 zp_logit, float scale_logit, int32 zp_feat, then per cell 8 x (5 int8 logits, 1280 int8 feat)
 * out: per cell float src[5], tta[5], lame[5]
 *   gcc -O2 -I firmware/wbc_dash tests/wbc_tta_check.c -lm -o /tmp/wbc_tta_check */
#include <stdio.h>
#include <stdlib.h>
#include "wbc_tta.h"

int main(int argc, char **argv)
{
  if (argc != 3) { fprintf(stderr, "usage: %s in.bin out.bin\n", argv[0]); return 2; }
  FILE *fi = fopen(argv[1], "rb"), *fo = fopen(argv[2], "wb");
  if (!fi || !fo) { perror("open"); return 2; }
  int32_t n, zpl, zpf; float scl;
  if (fread(&n, 4, 1, fi) != 1 || fread(&zpl, 4, 1, fi) != 1 || fread(&scl, 4, 1, fi) != 1 || fread(&zpf, 4, 1, fi) != 1)
    return 3;
  static int16_t feat[WBC_LAME_RING * WBC_TTA_D];
  static int64_t gram[WBC_LAME_RING * WBC_LAME_RING];
  wbc_lame_t L = { .feat = feat, .gram = gram };
  wbc_lame_reset(&L);
  int8_t lg[WBC_TTA_NC], ft[WBC_TTA_D];
  for (int i = 0; i < n; i++)
  {
    double acc[WBC_TTA_NC] = {0}, p0[WBC_TTA_NC], pv[WBC_TTA_NC];
    int16_t fs[WBC_TTA_D] = {0};
    for (int v = 0; v < WBC_TTA_VIEWS; v++)
    {
      if (fread(lg, 1, WBC_TTA_NC, fi) != WBC_TTA_NC || fread(ft, 1, WBC_TTA_D, fi) != WBC_TTA_D) return 3;
      wbc_softmax_q(lg, zpl, scl, pv);
      for (int c = 0; c < WBC_TTA_NC; c++) { acc[c] += pv[c]; if (v == 0) p0[c] = pv[c]; }
      for (int d = 0; d < WBC_TTA_D; d++) fs[d] += (int16_t)((int)ft[d] - zpf);
    }
    float src[WBC_TTA_NC], tta[WBC_TTA_NC], lame[WBC_TTA_NC];
    for (int c = 0; c < WBC_TTA_NC; c++) { src[c] = (float)p0[c]; tta[c] = (float)(acc[c] / WBC_TTA_VIEWS); }
    wbc_lame_push(&L, tta, fs, lame);
    fwrite(src, 4, WBC_TTA_NC, fo); fwrite(tta, 4, WBC_TTA_NC, fo); fwrite(lame, 4, WBC_TTA_NC, fo);
  }
  fclose(fo);
  return 0;
}
