/**
 * wbc_dash.c - six-screen WBC dashboard on the STM32N6570-DK LCD, with Source AND TTA8+LAME computed on the board.
 *
 * Added ONLY to the fw_lcd copy of ST's NPU_Validation project; no ST source file is edited (GNU ld --wrap hooks,
 * see wbc_dash.mk). The LCD bring-up (clocks, pins, LTDC, RIF, backlight) is v16's, unchanged.
 *
 * Per cell (one AiRunner invoke from the laptop, raw 128x128 RGB cell, over USB1 or the ST-LINK UART):
 *   1. M55: per-image colour normalisation in place (v16 code, = src/wbc/hostprep.py inorm_u8)
 *   2. NPU: the unchanged int8 network on the identity view (this is the Source prediction)
 *   3. NPU: 7 more runs on the other dihedral views, made on the M55 (= hostprep.dihedral_views_nhwc)
 *   4. M55: TTA8 mean of the 8 softmaxes + LAME over the last 65 cells (wbc_tta.h = deploy.Classifier / tta2.lame)
 *   5. the identity view's outputs are put back, so the laptop receives exactly the Source outputs as before
 *   6. one line per cell on the ST-LINK UART for the parity check, then the dashboard is updated
 * Model weights, network.c and the AiRunner protocol are unchanged. Benchmark screens use WBC_BENCH (generated from
 * the recorded 2,000-cell results); live screens use only what this board measures.
 *
 * Navigation: touch (GT911, polled over bit-banged I2C on PD14/PD4 from SysTick) and the USER1 button (next screen).
 */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "stm32n6xx_hal.h"
#include "stm32n6570_discovery_lcd.h"
#include "stai.h"
#include "stai_network.h"
#include "network.h"
#include "wbc_dash_params.h"

/* screens are drawn into a back buffer and copied to the displayed one in one go (no half-drawn frames) */
#define BACK_ADDR        0x91200000UL
static volatile uint16_t *fb_draw = (volatile uint16_t *)WBC_FB_ADDR;
#define FB               fb_draw
#include "wbc_dash_ui.h"
#define WBC_TTA_NC       WBC_N_CLASSES
#define WBC_TTA_D        WBC_FEAT_D
#include "wbc_tta.h"

#if LL_ATON_NETWORK_OUT_1_SIZE_BYTES == WBC_N_CLASSES && LL_ATON_NETWORK_OUT_2_SIZE_BYTES == WBC_FEAT_D
#define WBC_LOGIT_IDX 0
#define WBC_FEAT_IDX  1
#elif LL_ATON_NETWORK_OUT_2_SIZE_BYTES == WBC_N_CLASSES && LL_ATON_NETWORK_OUT_1_SIZE_BYTES == WBC_FEAT_D
#define WBC_LOGIT_IDX 1
#define WBC_FEAT_IDX  0
#else
#error "expected network outputs of WBC_N_CLASSES and WBC_FEAT_D bytes"
#endif
#if LL_ATON_NETWORK_IN_1_SIZE_BYTES != (WBC_IMG_W * WBC_IMG_H * 3)
#error "network input is not a 128x128x3 uint8 image"
#endif

/* PSRAM (xSPI1, memory mapped by main.c; gen_dash_params.py checks the network does not use it):
 * 0x91000000 frame buffer (750 KiB) | 0x91100000 raw cell copy (48 KiB) | 0x91110000 normalised cell (48 KiB)
 * 0x91120000 LAME features 65 x 1280 int16 (162.5 KiB) | 0x91150000 LAME Gram matrix 65 x 65 int64 (33 KiB)
 * 0x91200000 back buffer for drawing (750 KiB) */
#define IMG_BYTES        (WBC_IMG_W * WBC_IMG_H * 3)
#define RAW_ADDR         0x91100000UL
#define NORM_ADDR        0x91110000UL
#define LAME_FEAT_ADDR   0x91120000UL
#define LAME_GRAM_ADDR   0x91150000UL
#if WBC_FB_ADDR + 800UL * 480UL * 2UL > RAW_ADDR
#error "frame buffer overlaps the dashboard buffers"
#endif

/* ------------------------------------------------------------------ state */
static int      lcd_ok;
static volatile int busy;          /* an inference was started and has not finished yet */
static volatile int in_pipeline;   /* the hook is drawing / running views: SysTick must not draw */
static uint32_t t_start;           /* DWT cycles */
static uint32_t t_cell0;           /* DWT cycles when the cell arrived */
static uint32_t pre_cycles;
static wbc_live_t L;
static volatile int screen = SCR_LIVE;
static volatile int want_screen = -1;
static wbc_lame_t lame;
static int have_img;
static int8_t keep_logit[WBC_N_CLASSES], keep_feat[WBC_FEAT_D];
extern uint8_t _ebss;              /* linker: end of static RAM use */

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


/* ------------------------------------------------------------------ dashboard drawing */
static int lcd_running;            /* panel is on: draw into the back buffer, then copy */
static void dash_redraw_full(void)
{
  uint32_t t0 = cyc_now();
  L.t_now_ms = HAL_GetTick();
  fb_draw = (volatile uint16_t *)(lcd_running ? BACK_ADDR : WBC_FB_ADDR);
  draw_screen(screen, &L, have_img ? (const uint8_t *)RAW_ADDR : NULL);
  if (lcd_running)
  {
    volatile uint32_t *d = (volatile uint32_t *)WBC_FB_ADDR, *s = (volatile uint32_t *)BACK_ADDR;
    for (uint32_t i = 0; i < SCR_W * SCR_H / 2U; i++) d[i] = s[i];
  }
  fb_flush();
  L.draw_us = cyc_to_us(cyc_now() - t0);
}

/* ------------------------------------------------------------------ LCD bring-up */
/* LTDC pixel clock 25 MHz from PLL1 (800 MHz in this firmware) / 32, so PLL4 stays untouched. */
/* LTDC pixel clock, selected at build time with WBC_LCD_CLK (wbc_lcd.mk, environment variable):
 *   1 (default, v16) = exactly ST's STM32CubeN6 LTDC example: PLL4 from HSI (M=1, N=25, P1=P2=1 -> 1600 MHz),
 *                      IC16 = PLL4/64 = 25 MHz. PLL4 is unused by NPU_Validation; PLL1-3 are not touched.
 *   0                = v9-v15: IC16 = PLL1 (800 MHz, CPU PLL)/32 = 25 MHz
 *   2                = diagnosis only: LTDC kernel clock = PCLK5 (wrong pixel rate for the panel) */
#ifndef WBC_LCD_CLK
#define WBC_LCD_CLK 1
#endif
HAL_StatusTypeDef MX_LTDC_ClockConfig(LTDC_HandleTypeDef *hltdc)
{
  (void)hltdc;
  RCC_PeriphCLKInitTypeDef clk = {0};
  clk.PeriphClockSelection = RCC_PERIPHCLK_LTDC;
#if WBC_LCD_CLK == 2
  clk.LtdcClockSelection = RCC_LTDCCLKSOURCE_PCLK5;
#elif WBC_LCD_CLK == 1
  RCC_OscInitTypeDef osc = {0};
  osc.OscillatorType = RCC_OSCILLATORTYPE_NONE;
  osc.PLL1.PLLState = RCC_PLL_NONE;
  osc.PLL2.PLLState = RCC_PLL_NONE;
  osc.PLL3.PLLState = RCC_PLL_NONE;
  osc.PLL4.PLLState = RCC_PLL_ON;
  osc.PLL4.PLLSource = RCC_PLLSOURCE_HSI;
  osc.PLL4.PLLM = 1;
  osc.PLL4.PLLN = 25;
  osc.PLL4.PLLFractional = 0;
  osc.PLL4.PLLP1 = 1;
  osc.PLL4.PLLP2 = 1;
  if (HAL_RCC_OscConfig(&osc) != HAL_OK)
    return HAL_ERROR;
  clk.LtdcClockSelection = RCC_LTDCCLKSOURCE_IC16;
  clk.ICSelection[RCC_IC16].ClockSelection = RCC_ICCLKSOURCE_PLL4;
  clk.ICSelection[RCC_IC16].ClockDivider = 64;
#else
  clk.LtdcClockSelection = RCC_LTDCCLKSOURCE_IC16;
  clk.ICSelection[RCC_IC16].ClockSelection = RCC_ICCLKSOURCE_PLL1;
  clk.ICSelection[RCC_IC16].ClockDivider = 800000000U / 25000000U;
#endif
  return HAL_RCCEx_PeriphCLKConfig(&clk);
}

/* v15: RIF is set AFTER the LTDC registers are configured, and only for the layer we use, exactly as ST's
 * STM32CubeN6 example Projects/STM32N6570-DK/Examples/LTDC/LTDC_Horizontal_Mirroring (MX_LTDC_Init, "USER CODE
 * LTDC_Init 2"). v9-v14 secured the whole LTDC (RISC LTDC) first; every one of them stopped on the first LTDC
 * register access. */
static void lcd_rif_config(void)
{
  __HAL_RCC_RIFSC_CLK_ENABLE();
  RIMC_MasterConfig_t m = {0};
  m.MasterCID = RIF_CID_1;
  m.SecPriv = RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV;
  HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_LTDC1, &m);              /* LTDC layer 1 reads the frame buffer */
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_LTDCL1, RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
}

/* Start-up stages (set at build time with WBC_LCD_STAGE=0/1/2, see board_load_lcd_v11.sh):
 *   0 = no LCD at all (hooks + M55 colour normalisation only)
 *   1 = panel + LTDC on, backlight never switched on (screen content is only faintly visible)
 *   2 = full demo, backlight switched on with a soft start
 * v11: the LCD is brought up AFTER the debugger has detached (n6_loader detaches at main.c:134, the call of
 * aiValidationInit), and the panel supplies are switched on one at a time instead of all at once (BSP_LCD_Init
 * switches panel, display-enable and 100 % backlight on together inside LTDC_MspInit). */
#ifndef WBC_LCD_STAGE
#define WBC_LCD_STAGE 2
#endif
#ifndef WBC_LCD_DETACH_WAIT_MS
#define WBC_LCD_DETACH_WAIT_MS 2000U     /* let n6_loader / gdb finish detaching before the panel draws current */
#endif
#ifndef WBC_LCD_BL_RAMP_MS
#define WBC_LCD_BL_RAMP_MS 600U          /* backlight soft start */
#endif

/* Start-up breadcrumbs written straight to USART1 (configured by main.c), before the AiRunner link is used. */
static void crumb(const char *s)
{
  for (; *s; s++)
  {
    uint32_t n = 1000000U;
    while (!(USART1->ISR & USART_ISR_TXE_TXFNF) && --n) {}
    USART1->TDR = (uint8_t)*s;
  }
  uint32_t n = 1000000U;
  while (!(USART1->ISR & USART_ISR_TC) && --n) {}
}

/* busy wait on the DWT cycle counter; falls back to HAL_Delay if the counter does not run */
static void delay_us(uint32_t us)
{
  cyc_init();
  uint32_t mhz = HAL_RCC_GetCpuClockFreq() / 1000000U;
  uint32_t t0 = cyc_now();
  for (volatile int k = 0; k < 64; k++) {}
  if (cyc_now() == t0 || mhz == 0U)
  {
    HAL_Delay(us / 1000U + 1U);
    return;
  }
  while ((cyc_now() - t0) < us * mhz) {}
}
static void delay_ms(uint32_t ms) { while (ms--) delay_us(1000U); }

/* ------------------------------------------------------------------ v12 diagnostics */
/* "name=0x12345678 " into the UART, without printf (also safe inside a fault handler) */
static void crumb_hex(const char *name, uint32_t v)
{
  char b[16];
  int k = 0;
  crumb(name);
  b[k++] = '='; b[k++] = '0'; b[k++] = 'x';
  for (int i = 7; i >= 0; i--) b[k++] = "0123456789abcdef"[(v >> (4 * i)) & 0xFU];
  b[k++] = ' '; b[k] = 0;
  crumb(b);
}

/* Fault report: v11 stopped after "D LTDC init" with no message and the board still on USB. The stock fault
 * handlers are silent while(1) loops, so v12 copies the vector table to RAM and points the fault vectors here. */
void __attribute__((used)) wbc_fault_report(uint32_t *sp, uint32_t exc_return)
{
  crumb("\r\n[wbc-lcd] FAULT ");
  crumb_hex("IPSR", __get_IPSR());
  crumb_hex("CFSR", SCB->CFSR);
  crumb_hex("HFSR", SCB->HFSR);
  crumb_hex("BFAR", SCB->BFAR);
  crumb_hex("MMFAR", SCB->MMFAR);
#if defined(__ARM_FEATURE_CMSE) && (__ARM_FEATURE_CMSE == 3U)
  crumb_hex("SFSR", SAU->SFSR);
  crumb_hex("SFAR", SAU->SFAR);
#endif
  crumb_hex("EXC", exc_return);
  crumb_hex("PC", sp[6]);
  crumb_hex("LR", sp[5]);
  crumb("\r\n[wbc-lcd] board stopped (fault); send this line\r\n");
  for (;;) {}
}
__attribute__((naked)) static void wbc_fault_entry(void)
{
  __asm volatile(
    "tst lr, #4      \n"
    "ite eq          \n"
    "mrseq r0, msp   \n"
    "mrsne r0, psp   \n"
    "mov r1, lr      \n"
    "b wbc_fault_report \n");
}

/* Illegal-access controller: reports blocked accesses (RIF) during the LCD bring-up only */
static volatile uint32_t iac_events;
static int iac_watch;
void IAC_IRQHandler(void)
{
  for (int i = 0; i < 5; i++)
  {
    uint32_t v = IAC->ISR[i];
    if (v)
    {
      char n[9] = "IAC_ISR0";
      n[7] = (char)('0' + i);
      crumb("[wbc-lcd] ILLEGAL ACCESS ");
      crumb_hex(n, v);
      crumb("\r\n");
      IAC->ICR[i] = v;
    }
  }
  if (++iac_events > 20U)
  {
    for (int i = 0; i < 5; i++) IAC->IER[i] = 0;
    crumb("[wbc-lcd] IAC: too many events, reporting stopped\r\n");
  }
}
static void iac_start(void)
{
  __HAL_RCC_IAC_CLK_ENABLE();
  for (int i = 0; i < 5; i++)
  {
    uint32_t v = IAC->ISR[i];
    if (v)
    {
      char n[9] = "IAC_OLD0";
      n[7] = (char)('0' + i);
      crumb("[wbc-lcd] earlier illegal access (before the LCD) ");
      crumb_hex(n, v);
      crumb("\r\n");
      IAC->ICR[i] = v;
    }
  }
  for (int i = 0; i < 5; i++) IAC->IER[i] = 0xFFFFFFFFU;
  NVIC_SetPriority(IAC_IRQn, 0);
  NVIC_ClearPendingIRQ(IAC_IRQn);
  NVIC_EnableIRQ(IAC_IRQn);
  iac_watch = 1;
}
static void iac_stop(void)
{
  if (!iac_watch) return;
  for (int i = 0; i < 5; i++) IAC->IER[i] = 0;
  NVIC_DisableIRQ(IAC_IRQn);
  iac_watch = 0;
}

static uint32_t vt_ram[256] __attribute__((aligned(1024)));
static void fault_report_install(void)
{
  const uint32_t *old = (const uint32_t *)SCB->VTOR;
  for (int i = 0; i < 256; i++) vt_ram[i] = old[i];
  for (int i = 3; i <= 7; i++) vt_ram[i] = (uint32_t)wbc_fault_entry;  /* HardFault, MemManage, BusFault, UsageFault, SecureFault */
  vt_ram[16 + IAC_IRQn] = (uint32_t)IAC_IRQHandler;
  /* v13: the core fetches vectors from memory, not from the data cache: write the table back first.
   * (v12 locked up on the next SysTick: CFSR=IBUSERR, PC=0xEFFFFFFE, VTOR=vt_ram, because this clean was missing) */
  SCB_CleanDCache_by_Addr((void *)vt_ram, (int32_t)sizeof vt_ram);
  __DSB();
  SCB->VTOR = (uint32_t)vt_ram;
  __DSB(); __ISB();
  crumb_hex("[wbc-lcd] fault reporter on, old VTOR", (uint32_t)old);
  crumb("\r\n");
}

static LTDC_HandleTypeDef hltdc_wbc;

static void gpio_out(GPIO_TypeDef *port, uint32_t pins, GPIO_PinState level)
{
  GPIO_InitTypeDef g = {0};
  HAL_GPIO_WritePin(port, pins, level);          /* set the level first so the pin never glitches */
  g.Pin = pins;
  g.Mode = GPIO_MODE_OUTPUT_PP;
  g.Pull = GPIO_NOPULL;
  g.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(port, &g);
  HAL_GPIO_WritePin(port, pins, level);
}
static void gpio_af14(GPIO_TypeDef *port, uint32_t pins)
{
  GPIO_InitTypeDef g = {0};
  g.Pin = pins;
  g.Mode = GPIO_MODE_AF_PP;
  g.Pull = GPIO_NOPULL;
  g.Speed = GPIO_SPEED_FREQ_HIGH;
  g.Alternate = GPIO_AF14_LCD;
  HAL_GPIO_Init(port, &g);
}

/* Same pins, alternate functions and LTDC timings as the BSP (stm32n6570_discovery_lcd.c LTDC_MspInit /
 * MX_LTDC_Init / MX_LTDC_ConfigLayer), but with the control lines sequenced:
 *   backlight, panel power, display enable held LOW -> LTDC running -> panel on -> DE on -> backlight ramp */
static int lcd_bringup(void)
{
  char b[64];
  __HAL_RCC_GPIOA_CLK_ENABLE(); __HAL_RCC_GPIOB_CLK_ENABLE(); __HAL_RCC_GPIOD_CLK_ENABLE();
  __HAL_RCC_GPIOE_CLK_ENABLE(); __HAL_RCC_GPIOG_CLK_ENABLE(); __HAL_RCC_GPIOH_CLK_ENABLE();
  __HAL_RCC_GPIOQ_CLK_ENABLE();
  gpio_out(GPIOQ, GPIO_PIN_6, GPIO_PIN_RESET);     /* PQ6  LCD_BL_CTRL off */
  gpio_out(GPIOQ, GPIO_PIN_3, GPIO_PIN_RESET);     /* PQ3  LCD_ONOFF off   */
  gpio_out(GPIOG, GPIO_PIN_13, GPIO_PIN_RESET);    /* PG13 LCD_DE off      */
  gpio_out(GPIOE, GPIO_PIN_1, GPIO_PIN_RESET);     /* PE1  NRST: same state as the BSP leaves it */

  snprintf(b, sizeof b, "[wbc-lcd] B LTDC clock variant %d (RIF after set-up)\r\n", WBC_LCD_CLK);
  crumb(b);
  /* APB5 bus enable (RCC BUSENR.APB5EN, off after boot: BUSENR=0x097b in v15) - kept from v14 */
  WRITE_REG(RCC->BUSENSR, RCC_BUSENR_APB5EN);
  (void)READ_REG(RCC->BUSENR);
  if (MX_LTDC_ClockConfig(&hltdc_wbc) != HAL_OK) { crumb("[wbc-lcd] LTDC clock config FAILED\r\n"); return 0; }
  __HAL_RCC_LTDC_CLK_ENABLE();
  __HAL_RCC_LTDC_CLK_SLEEP_ENABLE();               /* keep refreshing while the CPU waits (WFE) for the NPU */

  crumb("[wbc-lcd] C LCD pins\r\n");
  gpio_af14(GPIOA, GPIO_PIN_0 | GPIO_PIN_1 | GPIO_PIN_2 | GPIO_PIN_7 | GPIO_PIN_8 | GPIO_PIN_15);
  gpio_af14(GPIOB, GPIO_PIN_13 | GPIO_PIN_14 | GPIO_PIN_2 | GPIO_PIN_4 | GPIO_PIN_11 | GPIO_PIN_12 | GPIO_PIN_15);
  gpio_af14(GPIOD, GPIO_PIN_8 | GPIO_PIN_9 | GPIO_PIN_15);
  gpio_af14(GPIOE, GPIO_PIN_11);
  gpio_af14(GPIOG, GPIO_PIN_0 | GPIO_PIN_1 | GPIO_PIN_6 | GPIO_PIN_8 | GPIO_PIN_11 | GPIO_PIN_12);
  gpio_af14(GPIOH, GPIO_PIN_3 | GPIO_PIN_4 | GPIO_PIN_6);

  crumb("[wbc-lcd] D LTDC init\r\n");
  crumb_hex("[wbc-lcd] D0 RCC APB5ENR", RCC->APB5ENR);
  crumb_hex("IC16CFGR", RCC->IC16CFGR);
  crumb_hex("DIVENR", RCC->DIVENR);
  crumb_hex("BUSENR", RCC->BUSENR);
  crumb_hex("APB5RSTR", RCC->APB5RSTR);
  crumb_hex("CCIPR4", RCC->CCIPR4);
  crumb_hex("PLL4CFGR1", RCC->PLL4CFGR1);
  crumb("\r\n[wbc-lcd] D1 read LTDC registers\r\n");
  crumb_hex("[wbc-lcd] D1 LTDC GCR", LTDC->GCR);
  crumb_hex("SSCR", LTDC->SSCR);
  crumb("\r\n[wbc-lcd] D2 HAL_LTDC_Init\r\n");
  hltdc_wbc.Instance = LTDC;
  if (MX_LTDC_Init(&hltdc_wbc, SCR_W, SCR_H) != HAL_OK) { crumb("[wbc-lcd] LTDC init FAILED\r\n"); return 0; }
  crumb_hex("[wbc-lcd] D3 LTDC init done, GCR", LTDC->GCR);
  crumb("\r\n[wbc-lcd] D4 layer config\r\n");
  MX_LTDC_LayerConfig_t layer = {0};
  layer.X0 = 0; layer.X1 = SCR_W; layer.Y0 = 0; layer.Y1 = SCR_H;
  layer.PixelFormat = LTDC_PIXEL_FORMAT_RGB565;
  layer.Address = WBC_FB_ADDR;
  if (MX_LTDC_ConfigLayer(&hltdc_wbc, 0, &layer) != HAL_OK) { crumb("[wbc-lcd] LTDC layer FAILED\r\n"); return 0; }

  crumb_hex("[wbc-lcd] D5 layer done, ISR", LTDC->ISR);
  crumb("\r\n[wbc-lcd] D6 RIF for LTDC layer 1 (after set-up, as ST's example)\r\n");
  lcd_rif_config();
  crumb("\r\n[wbc-lcd] E panel power on\r\n");
  HAL_GPIO_WritePin(GPIOQ, GPIO_PIN_3, GPIO_PIN_SET);
  delay_ms(50);
  crumb("[wbc-lcd] F display enable\r\n");
  HAL_GPIO_WritePin(GPIOG, GPIO_PIN_13, GPIO_PIN_SET);
  delay_ms(50);
#if WBC_LCD_STAGE >= 2
  snprintf(b, sizeof b, "[wbc-lcd] G backlight soft start %u ms\r\n", (unsigned)WBC_LCD_BL_RAMP_MS);
  crumb(b);
  /* software PWM at 1 kHz on PQ6, duty 0 -> 100 % */
  for (uint32_t t = 0; t < WBC_LCD_BL_RAMP_MS; t++)
  {
    uint32_t on_us = (t * 1000U) / WBC_LCD_BL_RAMP_MS;
    if (on_us) { HAL_GPIO_WritePin(GPIOQ, GPIO_PIN_6, GPIO_PIN_SET); delay_us(on_us); }
    if (on_us < 1000U) { HAL_GPIO_WritePin(GPIOQ, GPIO_PIN_6, GPIO_PIN_RESET); delay_us(1000U - on_us); }
  }
  HAL_GPIO_WritePin(GPIOQ, GPIO_PIN_6, GPIO_PIN_SET);
#else
  crumb("[wbc-lcd] G backlight kept OFF (stage 1)\r\n");
#endif
  (void)b;
  return 1;
}

static void wbc_lcd_early(void)
{
  char b[128];
  cyc_init();
  snprintf(b, sizeof b, "\r\n[wbc-dash] v20 (dashboard, TTA8+LAME on the M55) stage %d, frame buffer 0x%08lx\r\n", WBC_LCD_STAGE,
           (unsigned long)WBC_FB_ADDR);
  crumb(b);
  crumb_hex("[wbc-lcd] reset cause RCC_RSR", RCC->RSR);
  crumb("\r\n");
#if WBC_LCD_STAGE == 0
  crumb("[wbc-lcd] LCD disabled (stage 0); colour normalisation on the M55 is active\r\n");
#else
  crumb("[wbc-lcd] LCD starts after the debugger has detached\r\n");
#endif
}

static void wbc_lcd_late(void)
{
#if WBC_LCD_STAGE == 0
  lcd_ok = 0;
  (void)lcd_bringup; (void)fault_report_install; (void)iac_start; (void)iac_stop; (void)delay_ms;
#else
  char b[64];
  snprintf(b, sizeof b, "[wbc-lcd] A debugger detached, waiting %u ms\r\n", (unsigned)WBC_LCD_DETACH_WAIT_MS);
  crumb(b);
  delay_ms(WBC_LCD_DETACH_WAIT_MS);
  fault_report_install();
  (void)iac_start; (void)iac_stop;   /* v15: illegal-access reporting off (fewer moving parts) */
  memset((void *)WBC_FB_ADDR, 0, SCR_W * SCR_H * 2);
  lcd_ok = 1;                       /* draw into the frame buffer before the panel lights up */
  dash_redraw_full();
  int ok = lcd_bringup();
  delay_ms(100);                    /* let the LTDC fetch a few frames while illegal accesses are still reported */
  if (!ok)
  {
    lcd_ok = 0;
    return;
  }
  cyc_init();                       /* the debugger may have cleared DEMCR.TRCENA when it detached */
  lcd_running = 1;
  crumb("[wbc-lcd] H screen drawn, LCD ready\r\n");
#endif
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

/* ------------------------------------------------------------------ navigation: USER1 button + GT911 touch */
#ifndef WBC_TOUCH_SWAP
#define WBC_TOUCH_SWAP 0           /* bit 0: swap x/y, bit 1: mirror x, bit 2: mirror y (if taps land wrong) */
#endif
static int btn_idle = -1, btn_last;
static uint8_t gt_addr;            /* 7-bit address that answered, 0 = no touch panel */
static uint16_t gt_maxx = 800, gt_maxy = 480;
static int touch_down;

#define SCL_PORT GPIOD
#define SCL_PIN  GPIO_PIN_14
#define SDA_PORT GPIOD
#define SDA_PIN  GPIO_PIN_4
static void i2c_dly(void) { uint32_t t0 = cyc_now(); while ((cyc_now() - t0) < 4000U) {} }   /* ~5 us at 800 MHz */
static void scl(int v) { HAL_GPIO_WritePin(SCL_PORT, SCL_PIN, v ? GPIO_PIN_SET : GPIO_PIN_RESET); i2c_dly(); }
static void sda(int v) { HAL_GPIO_WritePin(SDA_PORT, SDA_PIN, v ? GPIO_PIN_SET : GPIO_PIN_RESET); i2c_dly(); }
static int sda_in(void) { return HAL_GPIO_ReadPin(SDA_PORT, SDA_PIN) == GPIO_PIN_SET; }
static void i2c_start(void) { sda(1); scl(1); sda(0); scl(0); }
static void i2c_stop(void) { sda(0); scl(1); sda(1); }
static int i2c_wr(uint8_t b)                     /* returns 1 on ACK */
{
  for (int i = 7; i >= 0; i--) { sda((b >> i) & 1); scl(1); scl(0); }
  sda(1); scl(1);
  int ack = !sda_in();
  scl(0);
  return ack;
}
static uint8_t i2c_rd(int ack)
{
  uint8_t b = 0;
  sda(1);
  for (int i = 7; i >= 0; i--) { scl(1); b = (uint8_t)((b << 1) | sda_in()); scl(0); }
  sda(ack ? 0 : 1); scl(1); scl(0); sda(1);
  return b;
}
static int gt_read(uint8_t a7, uint16_t reg, uint8_t *d, int n)
{
  i2c_start();
  if (!i2c_wr((uint8_t)(a7 << 1)) || !i2c_wr((uint8_t)(reg >> 8)) || !i2c_wr((uint8_t)reg)) { i2c_stop(); return 0; }
  i2c_start();
  if (!i2c_wr((uint8_t)((a7 << 1) | 1))) { i2c_stop(); return 0; }
  for (int i = 0; i < n; i++) d[i] = i2c_rd(i < n - 1);
  i2c_stop();
  return 1;
}
static int gt_write1(uint8_t a7, uint16_t reg, uint8_t v)
{
  i2c_start();
  int ok = i2c_wr((uint8_t)(a7 << 1)) && i2c_wr((uint8_t)(reg >> 8)) && i2c_wr((uint8_t)reg) && i2c_wr(v);
  i2c_stop();
  return ok;
}

static void nav_init(void)
{
  GPIO_InitTypeDef g = {0};
  __HAL_RCC_GPIOC_CLK_ENABLE();
  g.Pin = GPIO_PIN_13; g.Mode = GPIO_MODE_INPUT; g.Pull = GPIO_NOPULL;
  HAL_GPIO_Init(GPIOC, &g);
  btn_idle = btn_last = HAL_GPIO_ReadPin(GPIOC, GPIO_PIN_13) == GPIO_PIN_SET;
  /* touch: release the GT911 reset (PE1, shared with the panel; ST's BSP does the same after the LCD), then probe */
  __HAL_RCC_GPIOD_CLK_ENABLE();
  g.Pin = SCL_PIN | SDA_PIN; g.Mode = GPIO_MODE_OUTPUT_OD; g.Pull = GPIO_PULLUP; g.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOD, &g);
  HAL_GPIO_WritePin(GPIOD, SCL_PIN | SDA_PIN, GPIO_PIN_SET);
  HAL_GPIO_WritePin(GPIOE, GPIO_PIN_1, GPIO_PIN_SET);
  delay_ms(100);
  const uint8_t addrs[2] = { 0x5D, 0x14 };
  char b[96];
  for (int i = 0; i < 2 && !gt_addr; i++)
  {
    uint8_t id[4] = {0};
    if (gt_read(addrs[i], 0x8140, id, 4) && id[0] == '9')
    {
      uint8_t r[4];
      gt_addr = addrs[i];
      if (gt_read(gt_addr, 0x8048, r, 4))
      {
        uint16_t mx = (uint16_t)(r[0] | (r[1] << 8)), my = (uint16_t)(r[2] | (r[3] << 8));
        if (mx >= 100 && my >= 100) { gt_maxx = mx; gt_maxy = my; }
      }
      snprintf(b, sizeof b, "[wbc-dash] touch GT%c%c%c at 0x%02x, %ux%u\r\n", id[0], id[1], id[2], gt_addr,
               (unsigned)gt_maxx, (unsigned)gt_maxy);
      crumb(b);
    }
  }
  if (!gt_addr) crumb("[wbc-dash] no touch panel answered; the USER1 button changes screens\r\n");
  L.touch_ok = gt_addr != 0;
}

static void go_screen(int s)
{
  if (s < 0 || s >= N_SCREENS) return;
  if (in_pipeline) { want_screen = s; return; }    /* drawn at the end of the current cell */
  screen = s;
  dash_redraw_full();
}

static void nav_poll(void)                       /* SysTick, every 30 ms */
{
  if (!lcd_ok) return;
  int bt = HAL_GPIO_ReadPin(GPIOC, GPIO_PIN_13) == GPIO_PIN_SET;
  if (bt != btn_last) { btn_last = bt; if (bt != btn_idle) go_screen((screen + 1) % N_SCREENS); }
  if (!gt_addr || in_pipeline) return;
  uint8_t st = 0, xy[4];
  if (!gt_read(gt_addr, 0x814E, &st, 1)) return;
  if (!(st & 0x80)) return;
  int n = st & 0x0F;
  if (n && gt_read(gt_addr, 0x8150, xy, 4))
  {
    int x = xy[0] | (xy[1] << 8), y = xy[2] | (xy[3] << 8);
    if (WBC_TOUCH_SWAP & 1) { int t = x; x = y; y = t; }
    x = x * SCR_W / gt_maxx; y = y * SCR_H / gt_maxy;
    if (WBC_TOUCH_SWAP & 2) x = SCR_W - 1 - x;
    if (WBC_TOUCH_SWAP & 4) y = SCR_H - 1 - y;
    if (!touch_down && y >= NAV_Y - 10) go_screen(x / (SCR_W / N_SCREENS));
    touch_down = 1;
  }
  else touch_down = 0;
  gt_write1(gt_addr, 0x814E, 0);
}

extern void __real_HAL_IncTick(void);
void __wrap_HAL_IncTick(void)
{
  __real_HAL_IncTick();
  static uint32_t div;
  if (++div >= 30U) { div = 0; nav_poll(); }
}

/* ------------------------------------------------------------------ the per-cell pipeline */
/* Per-cell lines go to the ST-LINK UART only in the USB build: in the UART build that UART carries the AiRunner
 * protocol, and extra bytes would break it. */
static void cell_log(const char *s)
{
#if defined(USE_USB_CDC_CLASS)
  crumb(s);
#else
  (void)s;
#endif
}
static uint8_t *in0;

#if defined(LL_ATON_NETWORK_OUT_NUM) && (LL_ATON_NETWORK_OUT_NUM != 2)
#error "the dashboard expects 2 network outputs (logits and features)"
#endif
/* v18: what the last output query returned, printed when a run is reported as failed */
static stai_return_code dg_outs_rc;
static uint32_t dg_outs_n, dg_o0, dg_o1;
static int outs(stai_network *net, int8_t **lg, int8_t **ft)
{
  stai_ptr o[4] = {0};
  stai_size n = 4;
  dg_outs_rc = stai_network_get_outputs(net, o, &n);
  dg_outs_n = (uint32_t)n; dg_o0 = (uint32_t)(uintptr_t)o[0]; dg_o1 = (uint32_t)(uintptr_t)o[1];
  /* v19: do not use n. The project's template stai_network.h says STAI_NETWORK_OUT_NUM (1), so the runtime reports
   * n = 1, but it fills in every output buffer of the generated network (network.h: LL_ATON_NETWORK_OUT_NUM 2). */
  if (dg_outs_rc != STAI_SUCCESS || !o[0] || !o[1]) return 0;
  *lg = (int8_t *)o[WBC_LOGIT_IDX]; *ft = (int8_t *)o[WBC_FEAT_IDX];
  SCB_InvalidateDCache_by_Addr((void *)((uintptr_t)*lg & ~31U), 64);
  SCB_InvalidateDCache_by_Addr((void *)((uintptr_t)*ft & ~31U), WBC_FEAT_D + 64);
  return 1;
}

static void before_inference(stai_network *net)
{
  stai_ptr in[4] = {0};
  stai_size nin = 4;
  if (stai_network_get_inputs(net, in, &nin) != STAI_SUCCESS || nin < 1 || in[0] == NULL)
    return;
  in_pipeline = 1;
  cyc_init();
  t_cell0 = cyc_now();
  in0 = (uint8_t *)in[0];
  memcpy((void *)RAW_ADDR, in0, IMG_BYTES);              /* original colours, for the screen */
  inorm_in_place(in0);                                    /* cleans in0 from the D-cache for the NPU */
  memcpy((void *)NORM_ADDR, in0, IMG_BYTES);
  pre_cycles = cyc_now() - t_cell0;
  busy = 1;
  t_start = cyc_now();
}

extern stai_return_code __real_stai_network_run(stai_network *network, const stai_run_mode mode);
extern stai_return_code __real_stai_ext_network_run_continue(stai_network *network);

static void after_inference(stai_network *net, stai_return_code rc, int from_async)
{
  uint32_t npu_cyc = cyc_now() - t_start, npu0_cyc = npu_cyc, view_cyc = 0, t;
  busy = 0;
  int8_t *lg, *ft;
  /* v18: any code below STAI_ERROR_GENERIC is not an error (stai.h); RUNNING_* never reach here */
  int rc_ok = ((uint32_t)rc < (uint32_t)STAI_ERROR_GENERIC);
  int out_ok = rc_ok && outs(net, &lg, &ft);
  if (!out_ok)
  {
    L.npu_ok = 0;
    char e[176];
    snprintf(e, sizeof e, "[wbc-dash] NPU run failed: rc=0x%06lx async=%d status=0x%06lx outs_rc=0x%06lx n=%lu o0=0x%08lx o1=0x%08lx\r\n",
             (unsigned long)rc, from_async, (unsigned long)stai_ext_network_get_nn_run_status(net),
             (unsigned long)dg_outs_rc, (unsigned long)dg_outs_n, (unsigned long)dg_o0, (unsigned long)dg_o1);
    cell_log(e);
    in_pipeline = 0;
    if (lcd_ok) dash_redraw_full();
    return;
  }
  memcpy(keep_logit, lg, WBC_N_CLASSES); memcpy(keep_feat, ft, WBC_FEAT_D);
  double acc[WBC_N_CLASSES] = {0}, pv[WBC_N_CLASSES], p0[WBC_N_CLASSES];
  static int16_t fs[WBC_FEAT_D];
  uint32_t t_lame = cyc_now();
  wbc_softmax_q(lg, WBC_LOGIT_ZP, WBC_LOGIT_SCALE, p0);
  for (int c = 0; c < WBC_N_CLASSES; c++) acc[c] = p0[c];
  for (int d = 0; d < WBC_FEAT_D; d++) fs[d] = (int16_t)((int)ft[d] - WBC_FEAT_ZP);
  uint32_t lame_cyc = cyc_now() - t_lame;
  int ok = 1;
  if (from_async) stai_ext_network_new_inference(net);       /* the identity run is DONE: start a new one */
  for (int k = 1; k < WBC_TTA_VIEWS && ok; k++)
  {
    t = cyc_now();
    wbc_view((const uint8_t *)NORM_ADDR, in0, WBC_IMG_W, k);
    SCB_CleanDCache_by_Addr((void *)in0, IMG_BYTES);
    view_cyc += cyc_now() - t;
    t = cyc_now();
    stai_return_code r = __real_stai_network_run(net, STAI_MODE_SYNC);   /* runs to the end and resets */
    ok = (r == STAI_SUCCESS || r == STAI_DONE);
    npu_cyc += cyc_now() - t;
    if (!ok || !outs(net, &lg, &ft))
    {
      char e[176];
      snprintf(e, sizeof e, "[wbc-dash] view %d failed: r=0x%06lx status=0x%06lx outs_rc=0x%06lx n=%lu o0=0x%08lx o1=0x%08lx\r\n",
               k, (unsigned long)r, (unsigned long)stai_ext_network_get_nn_run_status(net), (unsigned long)dg_outs_rc,
               (unsigned long)dg_outs_n, (unsigned long)dg_o0, (unsigned long)dg_o1);
      cell_log(e);
      ok = 0; break;
    }
    t = cyc_now();
    wbc_softmax_q(lg, WBC_LOGIT_ZP, WBC_LOGIT_SCALE, pv);
    for (int c = 0; c < WBC_N_CLASSES; c++) acc[c] += pv[c];
    for (int d = 0; d < WBC_FEAT_D; d++) fs[d] = (int16_t)(fs[d] + ((int)ft[d] - WBC_FEAT_ZP));
    lame_cyc += cyc_now() - t;
  }
  /* v20: the application must reply with the identity (Source) outputs, written by the NPU as in the original
   * pipeline. Put the identity image back and run it once more, in the application's own mode (asynchronous: the
   * network is left DONE, as the application expects). Same input and network -> the same bytes, which is checked;
   * if not, the v19 fall-back (outputs written back by the CPU) is used and reported. */
  memcpy(in0, (const void *)NORM_ADDR, IMG_BYTES);
  SCB_CleanDCache_by_Addr((void *)in0, IMG_BYTES);
  t = cyc_now();
  stai_return_code rr;
  int rerun_ok;
  if (from_async)
  {
    rr = __real_stai_network_run(net, STAI_MODE_ASYNC);
    while (rr == STAI_RUNNING_WFE || rr == STAI_RUNNING_NO_WFE)
    {
      if (rr == STAI_RUNNING_WFE) __WFE();
      rr = __real_stai_ext_network_run_continue(net);
    }
    rerun_ok = (rr == STAI_DONE);
  }
  else
  {
    rr = __real_stai_network_run(net, STAI_MODE_SYNC);
    rerun_ok = (rr == STAI_SUCCESS || rr == STAI_DONE);
  }
  uint32_t rerun_cyc = cyc_now() - t;
  int8_t *olg, *oft;
  int same = 0;
  if (rerun_ok && outs(net, &olg, &oft))
    same = (memcmp(olg, keep_logit, WBC_N_CLASSES) == 0) && (memcmp(oft, keep_feat, WBC_FEAT_D) == 0);
  if (!same)
  {
    if (outs(net, &olg, &oft))
    {
      memcpy(olg, keep_logit, WBC_N_CLASSES); memcpy(oft, keep_feat, WBC_FEAT_D);
      SCB_CleanDCache_by_Addr((void *)((uintptr_t)olg & ~31U), 64);
      SCB_CleanDCache_by_Addr((void *)((uintptr_t)oft & ~31U), WBC_FEAT_D + 64);
    }
    char e[128];
    snprintf(e, sizeof e, "[wbc-dash] identity re-run rr=0x%06lx ok=%d: outputs differ or run failed, written back by the CPU\r\n",
             (unsigned long)rr, rerun_ok);
    cell_log(e);
  }
  if (!ok)
  {
    L.npu_ok = 0;
    cell_log("[wbc-dash] NPU run failed during the 8 views; TTA8+LAME skipped for this cell\r\n");
  }
  /* TTA8 mean + LAME */
  t = cyc_now();
  float pt[WBC_N_CLASSES], pl[WBC_N_CLASSES];
  for (int c = 0; c < WBC_N_CLASSES; c++) pt[c] = (float)(acc[c] / WBC_TTA_VIEWS);
  if (ok) wbc_lame_push(&lame, pt, fs, pl);
  else for (int c = 0; c < WBC_N_CLASSES; c++) pl[c] = (float)p0[c];
  lame_cyc += cyc_now() - t;
  uint32_t board_cyc = cyc_now() - t_cell0;
  /* live statistics */
  int top0 = 0, top1 = 0;
  for (int c = 1; c < WBC_N_CLASSES; c++) { if (p0[c] > p0[top0]) top0 = c; if (pl[c] > pl[top1]) top1 = c; }
  L.n++;
  if (L.n == 1) L.t_first_ms = HAL_GetTick();
  L.have_cell = 1; have_img = 1; L.npu_ok = ok;
  L.top[0] = top0; L.top[1] = top1;
  for (int c = 0; c < WBC_N_CLASSES; c++) { L.p[0][c] = (float)p0[c]; L.p[1][c] = pl[c]; }
  L.npu_src_us = cyc_to_us(npu0_cyc); L.npu_all_us = cyc_to_us(npu_cyc);
  L.pre_us = cyc_to_us(pre_cycles); L.views_us = cyc_to_us(view_cyc); L.lame_us = cyc_to_us(lame_cyc);
  L.board_us = cyc_to_us(board_cyc);
  L.sum_npu_src_us += L.npu_src_us; L.sum_npu_all_us += L.npu_all_us; L.sum_board_us += L.board_us;
  L.sum_npu_busy_us += L.npu_all_us; L.sum_m55_us += L.pre_us + L.views_us + L.lame_us + L.draw_us;
  if (L.n == 1 || L.npu_src_us < L.min_npu_src_us) L.min_npu_src_us = L.npu_src_us;
  if (L.npu_src_us > L.max_npu_src_us) L.max_npu_src_us = L.npu_src_us;
  L.agree += (top0 == top1);
  L.cnt[0][top0]++; L.cnt[1][top1]++;
  /* one line per cell for the laptop parity check (probabilities x 1e6, no float printf) */
  char b[232];
  snprintf(b, sizeof b, "[wbc] n=%lu src=%d tta=%d ok=%d npu1=%lu npu8=%lu board=%lu ps=%ld,%ld,%ld,%ld,%ld pl=%ld,%ld,%ld,%ld,%ld rerun=%lu same=%d\r\n",
           (unsigned long)L.n, top0, top1, ok, (unsigned long)L.npu_src_us, (unsigned long)L.npu_all_us,
           (unsigned long)L.board_us,
           (long)(p0[0] * 1e6), (long)(p0[1] * 1e6), (long)(p0[2] * 1e6), (long)(p0[3] * 1e6), (long)(p0[4] * 1e6),
           (long)(pl[0] * 1e6f), (long)(pl[1] * 1e6f), (long)(pl[2] * 1e6f), (long)(pl[3] * 1e6f), (long)(pl[4] * 1e6f),
           (unsigned long)cyc_to_us(rerun_cyc), same);
  cell_log(b);
  if (want_screen >= 0) { screen = want_screen; want_screen = -1; }
  if (lcd_ok) dash_redraw_full();
  in_pipeline = 0;
}

extern void __real_set_clk_sleep_mode(void);
void __wrap_set_clk_sleep_mode(void)
{
  __real_set_clk_sleep_mode();
  wbc_lcd_early();
}

/* main.c calls aiValidationInit(); n6_loader's gdb stops there, detaches and quits, so this runs without
 * the debugger attached. */
extern int __real_aiValidationInit(void);
int __wrap_aiValidationInit(void)
{
  L.cpu_hz = HAL_RCC_GetCpuClockFreq();
  L.ram_static = (uint32_t)((uintptr_t)&_ebss - 0x34000000UL);
  L.ram_total = 1024U * 1024U;
  L.npu_ok = 1;
#if defined(USE_USB_CDC_CLASS)
  L.usb_link = 1;
#endif
  lame.feat = (int16_t *)LAME_FEAT_ADDR;
  lame.gram = (int64_t *)LAME_GRAM_ADDR;
  wbc_lame_reset(&lame);
  L.lame_ring_bytes = WBC_LAME_RING * WBC_FEAT_D * 2U + WBC_LAME_RING * WBC_LAME_RING * 8U;
  wbc_lcd_late();
  L.lcd_ok = lcd_ok;
  if (lcd_ok)
  {
    nav_init();
    dash_redraw_full();
  }
  crumb("[wbc-dash] ready: send raw cells (scripts/wbc/dash/dash_stream_wbc.py)\r\n");
  return __real_aiValidationInit();
}

/* v18: trace how the application calls the runtime (first 2 cells, at most 24 lines), ST-LINK UART, USB build */
static uint32_t tr_lines, tr_cont, tr_cell;
static void trace_call(const char *what, int mode, stai_return_code rc)
{
#if defined(USE_USB_CDC_CLASS)
  if (tr_cell > 2U || tr_lines >= 24U) return;
  char e[96];
  snprintf(e, sizeof e, "[wbc-trace] cell %lu %s%d rc=0x%06lx busy=%d\r\n", (unsigned long)tr_cell, what, mode,
           (unsigned long)rc, (int)busy);
  crumb(e); tr_lines++;
#else
  (void)what; (void)mode; (void)rc; (void)tr_lines;
#endif
}

stai_return_code __wrap_stai_network_run(stai_network *network, const stai_run_mode mode)
{
  tr_cell++;
  before_inference(network);
  stai_return_code rc = __real_stai_network_run(network, mode);
  trace_call("run mode=", (int)mode, rc);
  tr_cont = 0;
  if (busy && rc != STAI_RUNNING_WFE && rc != STAI_RUNNING_NO_WFE)
    after_inference(network, rc, 0);
  return rc;
}

stai_return_code __wrap_stai_ext_network_run_continue(stai_network *network)
{
  stai_return_code rc = __real_stai_ext_network_run_continue(network);
  tr_cont++;
  if (rc != STAI_RUNNING_WFE && rc != STAI_RUNNING_NO_WFE)
    trace_call("continue, last of calls=", (int)tr_cont, rc);
  if (busy && rc != STAI_RUNNING_WFE && rc != STAI_RUNNING_NO_WFE)
    after_inference(network, rc, 1);
  return rc;
}
