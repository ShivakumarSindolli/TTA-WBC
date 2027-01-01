/**
 * wbc_tta.h - TTA8 + LAME for the WBC dashboard, on the Cortex-M55 (port of the laptop code; no HAL, no malloc).
 *
 * Python reference (unchanged, used for the 2,000-cell benchmark):
 *   src/wbc/hostprep.py  dihedral_views_nhwc   8 views: [transpose?][flip W?][flip H?]
 *   src/wbc/deploy.py    Classifier           p = mean_v softmax(logits_v), f = mean_v feature_v,
 *                                             ring of the last window+1 = 65 cells, LAME, keep the newest row
 *   src/wbc/tta2.py      lame                 cosine kNN (k = 5, self excluded), W = (A + A^T) / 2,
 *                                             z <- softmax(log p + W z), 10 iterations
 * Port notes
 *   - features stay as integer sums over the 8 views of (q - zp); the cosine similarity of the dequantised mean
 *     feature is the same number (scale and 1/8 cancel), so no float rounding enters the kNN choice before the dot
 *     products, which are exact in 64-bit integers.
 *   - ring order does not change LAME's result (it is permutation-equivariant); kNN ties keep the lower ring slot.
 * The same file is compiled on the laptop by tests/wbc_tta_check.c for the parity test against the Python code.
 */
#ifndef WBC_TTA_H
#define WBC_TTA_H
#include <stdint.h>
#include <string.h>
#include <math.h>

#ifndef WBC_TTA_NC
#define WBC_TTA_NC      5
#endif
#ifndef WBC_TTA_D
#define WBC_TTA_D       1280
#endif
#define WBC_TTA_VIEWS   8
#define WBC_LAME_WINDOW 64                       /* deploy.Classifier(window=64): ring holds window + 1 cells */
#define WBC_LAME_RING   (WBC_LAME_WINDOW + 1)
#define WBC_LAME_K      5
#define WBC_LAME_ITERS  10

/* view k = 4*t + 2*fh + fv of an HxWx3 image (H == W): out[r][c] = y[r'][c'],
 * r' = fv ? H-1-r : r, c' = fh ? W-1-c : c, y = t ? x^T : x */
static void wbc_view(const uint8_t *src, uint8_t *dst, int n, int k)
{
  const int t = (k >> 2) & 1, fh = (k >> 1) & 1, fv = k & 1;
  for (int r = 0; r < n; r++)
  {
    const int rr = fv ? n - 1 - r : r;
    for (int c = 0; c < n; c++)
    {
      const int cc = fh ? n - 1 - c : c;
      const uint8_t *s = t ? src + (cc * n + rr) * 3 : src + (rr * n + cc) * 3;
      uint8_t *d = dst + (r * n + c) * 3;
      d[0] = s[0]; d[1] = s[1]; d[2] = s[2];
    }
  }
}

/* softmax of int8 logits, in double like deploy.softmax (numpy float64) */
static void wbc_softmax_q(const int8_t *q, int zp, float scale, double *p)
{
  double z[WBC_TTA_NC], m = -1e300, s = 0.0;
  for (int i = 0; i < WBC_TTA_NC; i++)
  {
    z[i] = (double)((float)((int)q[i] - zp) * scale);   /* deploy dequantises in float32 */
    if (z[i] > m) m = z[i];
  }
  for (int i = 0; i < WBC_TTA_NC; i++) { p[i] = exp(z[i] - m); s += p[i]; }
  for (int i = 0; i < WBC_TTA_NC; i++) p[i] /= s;
}

typedef struct
{
  int16_t  *feat;          /* [WBC_LAME_RING][WBC_TTA_D]  sum over views of (q - zp) */
  int64_t  *gram;          /* [WBC_LAME_RING][WBC_LAME_RING] dot products of those sums */
  float     prob[WBC_LAME_RING][WBC_TTA_NC];
  int       count;         /* cells in the ring (<= WBC_LAME_RING) */
  int       head;          /* slot of the newest cell */
} wbc_lame_t;

static void wbc_lame_reset(wbc_lame_t *L) { L->count = 0; L->head = -1; }

/* add the newest cell: p = TTA mean probabilities (float32 as torch receives them), fs = feature sums.
 * Returns LAME's adjusted probabilities of the newest cell in out[]. */
static void wbc_lame_push(wbc_lame_t *L, const float *p, const int16_t *fs, float *out)
{
  const int R = WBC_LAME_RING;
  int slot = (L->head + 1) % R;
  if (L->count < R) { slot = L->count; L->count++; }
  L->head = slot;
  memcpy(L->feat + (size_t)slot * WBC_TTA_D, fs, sizeof(int16_t) * WBC_TTA_D);
  memcpy(L->prob[slot], p, sizeof(float) * WBC_TTA_NC);
  for (int j = 0; j < L->count; j++)
  {
    const int16_t *a = L->feat + (size_t)slot * WBC_TTA_D, *b = L->feat + (size_t)j * WBC_TTA_D;
    int64_t s = 0;
    for (int d = 0; d < WBC_TTA_D; d++) s += (int32_t)a[d] * (int32_t)b[d];
    L->gram[slot * R + j] = s; L->gram[j * R + slot] = s;
  }
  const int N = L->count;
  if (N < 2) { memcpy(out, p, sizeof(float) * WBC_TTA_NC); return; }
  /* slots in chronological order, so ties break like torch.topk on the Python buffer (oldest first) */
  int ord[WBC_LAME_RING];
  for (int i = 0; i < N; i++) ord[i] = (N < R) ? i : (L->head + 1 + i) % R;
  /* cosine similarities, float32 like F.normalize + matmul in torch */
  static float S[WBC_LAME_RING][WBC_LAME_RING];
  float nrm[WBC_LAME_RING];
  for (int i = 0; i < N; i++)
  {
    double g = (double)L->gram[ord[i] * R + ord[i]];
    nrm[i] = (float)sqrt(g > 0.0 ? g : 0.0);
    if (nrm[i] < 1e-12f) nrm[i] = 1e-12f;           /* F.normalize eps */
  }
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++)
      S[i][j] = (i == j) ? -1.0f : (float)((double)L->gram[ord[i] * R + ord[j]] / ((double)nrm[i] * (double)nrm[j]));
  /* symmetric kNN affinity */
  static float W[WBC_LAME_RING][WBC_LAME_RING];
  memset(W, 0, sizeof W);
  const int kk = WBC_LAME_K < N - 1 ? WBC_LAME_K : N - 1;
  for (int i = 0; i < N; i++)
  {
    int pick[WBC_LAME_K];
    for (int m = 0; m < kk; m++)
    {
      int best = -1;
      for (int j = 0; j < N; j++)
      {
        int used = 0;
        for (int u = 0; u < m; u++) used |= (pick[u] == j);
        if (!used && (best < 0 || S[i][j] > S[i][best])) best = j;
      }
      pick[m] = best;
      W[i][best] += 0.5f;
    }
  }
  for (int i = 0; i < N; i++)                         /* W = 0.5 (A + A^T): add the transposed half */
    for (int j = i + 1; j < N; j++)
    {
      float a = W[i][j], b = W[j][i];
      W[i][j] = W[j][i] = a + b;
    }
  /* iterations */
  static float lp[WBC_LAME_RING][WBC_TTA_NC], z[WBC_LAME_RING][WBC_TTA_NC], zn[WBC_LAME_RING][WBC_TTA_NC];
  for (int i = 0; i < N; i++)
    for (int c = 0; c < WBC_TTA_NC; c++)
    {
      float v = L->prob[ord[i]][c];
      lp[i][c] = logf(v < 1e-12f ? 1e-12f : v);
      z[i][c] = v;
    }
  for (int it = 0; it < WBC_LAME_ITERS; it++)
  {
    for (int i = 0; i < N; i++)
    {
      float a[WBC_TTA_NC], m = -1e30f, s = 0.0f;
      for (int c = 0; c < WBC_TTA_NC; c++)
      {
        float acc = 0.0f;
        for (int j = 0; j < N; j++) acc += W[i][j] * z[j][c];
        a[c] = lp[i][c] + acc;
        if (a[c] > m) m = a[c];
      }
      for (int c = 0; c < WBC_TTA_NC; c++) { a[c] = expf(a[c] - m); s += a[c]; }
      for (int c = 0; c < WBC_TTA_NC; c++) zn[i][c] = a[c] / s;
    }
    memcpy(z, zn, sizeof z);
  }
  memcpy(out, z[N - 1], sizeof(float) * WBC_TTA_NC);   /* ord[N-1] is the newest cell */
}
#endif
