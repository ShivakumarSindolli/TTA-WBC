/**
 * wbc_lcd.c - live WBC classification demo on the STM32N6570-DK 5" LCD.
 *
 * Added ONLY to a copy of ST's NPU_Validation project (fw_lcd/...), never to fw/. No ST source file is edited:
 * the hooks are GNU ld --wrap symbols (see wbc_lcd.mk).
 *
 *   set_clk_sleep_mode()                 -> original, then LCD init + start screen
 *   stai_network_run()                   -> BEFORE the NPU starts: draw the received cell (original colours),
 *                                           then per-image colour normalisation IN PLACE on the Cortex-M55
 *                                           (same maths as src/wbc/hostprep.py: inorm_u8)
 *   stai_network_run() / stai_ext_network_run_continue()
 *                                        -> when the inference is DONE: softmax of the int8 logits, draw the
 *                                           predicted class, confidence, all 5 probabilities and the NPU time
 *
 * The UART protocol (AiRunner / aiValidation), the int8 network.c and the weights in xSPI2 flash are unchanged.
 * The host must therefore send the RAW 128x128 RGB cell (scripts/wbc/lcd_demo_wbc.py does this).
 *
 * Frame buffer: RGB565 800x480 in the external hexadeca-SPI PSRAM (xSPI1, memory mapped by main.c), like ST's own
 * STM32N6 GettingStarted application. gen_lcd_params.py checks that the compiled network does not use that area.
 */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "stm32n6xx_hal.h"
#include "stm32n6570_discovery_lcd.h"
#include "fonts.h"
#include "stai.h"
#include "stai_network.h"
#include "network.h"
#include "wbc_lcd_params.h"

/* ------------------------------------------------------------------ layout + drawing */
#define FB               ((volatile uint16_t *)WBC_FB_ADDR)
#include "wbc_lcd_draw.h"


#if LL_ATON_NETWORK_OUT_1_SIZE_BYTES == WBC_N_CLASSES
#define WBC_LOGIT_IDX 0
#elif LL_ATON_NETWORK_OUT_2_SIZE_BYTES == WBC_N_CLASSES
#define WBC_LOGIT_IDX 1
#else
#error "no network output has WBC_N_CLASSES bytes"
#endif
#if LL_ATON_NETWORK_IN_1_SIZE_BYTES != (WBC_IMG_W * WBC_IMG_H * 3)
#error "network input is not a 128x128x3 uint8 image"
#endif

/* ------------------------------------------------------------------ state */
static int      lcd_ok;
static int      busy;              /* an inference was started and has not finished yet */
static uint32_t t_start;           /* DWT cycles */
static uint32_t pre_cycles;
static uint32_t n_cells;

/* ------------------------------------------------------------------ timing */
static void cyc_init(void)
{
#if defined(DCB)
  DCB->DEMCR |= DCB_DEMCR_TRCENA_Msk;
#else
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
#endif
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}
static inline uint32_t cyc_now(void) { return DWT->CYCCNT; }
static uint32_t cyc_to_us(uint32_t c)
{
  uint32_t mhz = HAL_RCC_GetCpuClockFreq() / 1000000U;
  return mhz ? c / mhz : 0;
}

/* ------------------------------------------------------------------ frame buffer cache maintenance */
static void fb_flush(void)
{
  SCB_CleanDCache_by_Addr((void *)WBC_FB_ADDR, SCR_W * SCR_H * 2);
}

/* ------------------------------------------------------------------ LCD bring-up */
/* LTDC pixel clock 25 MHz from PLL1 (800 MHz in this firmware) / 32, so PLL4 stays untouched. */
HAL_StatusTypeDef MX_LTDC_ClockConfig(LTDC_HandleTypeDef *hltdc)
{
  (void)hltdc;
  RCC_PeriphCLKInitTypeDef clk = {0};
  uint32_t pll1 = 800000000U;
  uint32_t div = pll1 / 25000000U;
  clk.PeriphClockSelection = RCC_PERIPHCLK_LTDC;
  clk.LtdcClockSelection = RCC_LTDCCLKSOURCE_IC16;
  clk.ICSelection[RCC_IC16].ClockSelection = RCC_ICCLKSOURCE_PLL1;
  clk.ICSelection[RCC_IC16].ClockDivider = div;
  return HAL_RCCEx_PeriphCLKConfig(&clk);
}

static void lcd_rif_config(void)
{
  RIMC_MasterConfig_t m = {0};
  m.MasterCID = RIF_CID_1;
  m.SecPriv = RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV;
  HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_LTDC1, &m);
  HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_LTDC2, &m);
  HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_DMA2D, &m);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_LTDC, RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_LTDCL1, RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_LTDCL2, RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_DMA2D, RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
}

static void wbc_lcd_init(void)
{
  cyc_init();
  __HAL_RCC_LTDC_CLK_SLEEP_ENABLE();    /* keep refreshing while the CPU waits (WFE) for the NPU */
  __HAL_RCC_DMA2D_CLK_SLEEP_ENABLE();
  lcd_rif_config();
  /* clear the frame buffer before the panel starts fetching it */
  memset((void *)WBC_FB_ADDR, 0, SCR_W * SCR_H * 2);
  fb_flush();
  if (BSP_LCD_Init(0, LCD_ORIENTATION_LANDSCAPE) != BSP_ERROR_NONE)
  {
    lcd_ok = 0;
    return;
  }
  /* LCD_LAYER_0_ADDRESS is patched to WBC_FB_ADDR in the copy's conf; set it again in case it was not */
  BSP_LCD_SetLayerAddress(0, 0, WBC_FB_ADDR);
  lcd_ok = 1;
  draw_static();
  draw_waiting();
  fb_flush();
}

/* ------------------------------------------------------------------ colour normalisation (inorm) */
/* x' = (x - mean_img) / max(std_img, 1) * sd_src + mu_src per channel, std with Bessel correction, then
 * round-half-even and clip to [0, 255]; float32 arithmetic in the same order as numpy in hostprep.inorm_u8. */
static void inorm_in_place(uint8_t *hwc)
{
#if WBC_INORM_ENABLED
  const uint32_t n = WBC_IMG_W * WBC_IMG_H;
  uint64_t s[3] = {0, 0, 0}, ss[3] = {0, 0, 0};
  for (uint32_t i = 0; i < n; i++)
  {
    for (int c = 0; c < 3; c++)
    {
      uint32_t v = hwc[3 * i + c];
      s[c] += v;
      ss[c] += v * v;
    }
  }
  uint8_t lut[3][256];
  for (int c = 0; c < 3; c++)
  {
    double mean = (double)s[c] / (double)n;
    double var = ((double)ss[c] - (double)s[c] * mean) / (double)(n - 1U);
    float mu = (float)mean;
    float sd = (float)sqrt(var > 0.0 ? var : 0.0);
    if (sd < 1.0f) sd = 1.0f;
    for (int v = 0; v < 256; v++)
    {
      float y = ((float)v - mu) / sd * WBC_INORM_SD[c] + WBC_INORM_MU[c];
      y = rintf(y);
      lut[c][v] = (uint8_t)(y < 0.0f ? 0.0f : (y > 255.0f ? 255.0f : y));
    }
  }
  for (uint32_t i = 0; i < n; i++)
  {
    hwc[3 * i + 0] = lut[0][hwc[3 * i + 0]];
    hwc[3 * i + 1] = lut[1][hwc[3 * i + 1]];
    hwc[3 * i + 2] = lut[2][hwc[3 * i + 2]];
  }
  SCB_CleanDCache_by_Addr((void *)hwc, (int32_t)(n * 3U));   /* the NPU reads this buffer from memory */
#else
  (void)hwc;
#endif
}

/* ------------------------------------------------------------------ hooks */
static void before_inference(stai_network *net)
{
  stai_ptr in[4] = {0};
  stai_size nin = 4;
  if (stai_network_get_inputs(net, in, &nin) != STAI_SUCCESS || nin < 1 || in[0] == NULL)
    return;
  if (lcd_ok)
    draw_cell(in[0]);                 /* original colours, as received over UART */
  uint32_t t1 = cyc_now();
  inorm_in_place(in[0]);
  pre_cycles = cyc_now() - t1;
  if (lcd_ok)
    fb_flush();
  busy = 1;
  t_start = cyc_now();
}

static void after_inference(stai_network *net, stai_return_code rc)
{
  uint32_t npu_us = cyc_to_us(cyc_now() - t_start);
  busy = 0;
  if (!lcd_ok)
    return;
  if (rc != STAI_SUCCESS && rc != STAI_DONE)
  {
    fill(PANEL_X, IMG_Y + 30, PANEL_W, 52, C_PANEL);
    text(PANEL_X, IMG_Y + 32, "NPU error", &Font24, 1, C_WARN, C_PANEL);
    fb_flush();
    return;
  }
  stai_ptr out[4] = {0};
  stai_size nout = 4;
  if (stai_network_get_outputs(net, out, &nout) != STAI_SUCCESS || nout <= WBC_LOGIT_IDX || !out[WBC_LOGIT_IDX])
    return;
  const int8_t *q = (const int8_t *)out[WBC_LOGIT_IDX];
  uintptr_t a = (uintptr_t)q & ~(uintptr_t)31U;
  SCB_InvalidateDCache_by_Addr((void *)a, 64);                  /* written by the NPU */
  float z[WBC_N_CLASSES], p[WBC_N_CLASSES], zmax = -1e30f, sum = 0.0f;
  int top = 0;
  for (int i = 0; i < WBC_N_CLASSES; i++)
  {
    z[i] = ((float)q[i] - (float)WBC_LOGIT_ZP) * WBC_LOGIT_SCALE;
    if (z[i] > zmax) { zmax = z[i]; top = i; }
  }
  for (int i = 0; i < WBC_N_CLASSES; i++) { p[i] = expf(z[i] - zmax); sum += p[i]; }
  for (int i = 0; i < WBC_N_CLASSES; i++) p[i] /= sum;
  n_cells++;
  draw_result(p, top, npu_us, cyc_to_us(pre_cycles), n_cells);
  fb_flush();
}

extern void __real_set_clk_sleep_mode(void);
void __wrap_set_clk_sleep_mode(void)
{
  __real_set_clk_sleep_mode();
  wbc_lcd_init();
}

extern stai_return_code __real_stai_network_run(stai_network *network, const stai_run_mode mode);
stai_return_code __wrap_stai_network_run(stai_network *network, const stai_run_mode mode)
{
  before_inference(network);
  stai_return_code rc = __real_stai_network_run(network, mode);
  if (busy && rc != STAI_RUNNING_WFE && rc != STAI_RUNNING_NO_WFE)
    after_inference(network, rc);
  return rc;
}

extern stai_return_code __real_stai_ext_network_run_continue(stai_network *network);
stai_return_code __wrap_stai_ext_network_run_continue(stai_network *network)
{
  stai_return_code rc = __real_stai_ext_network_run_continue(network);
  if (busy && rc != STAI_RUNNING_WFE && rc != STAI_RUNNING_NO_WFE)
    after_inference(network, rc);
  return rc;
}
