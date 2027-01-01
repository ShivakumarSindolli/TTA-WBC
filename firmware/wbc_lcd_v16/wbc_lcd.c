/**
 * wbc_lcd.c - live WBC classification demo on the STM32N6570-DK 5" LCD.
 *
 * Added ONLY to a copy of ST's NPU_Validation project (fw_lcd/...), never to fw/. No ST source file is edited:
 * the hooks are GNU ld --wrap symbols (see wbc_lcd.mk).
 *
 *   set_clk_sleep_mode()                 -> original, then a start-up message on the UART
 *   aiValidationInit()                   -> (debugger already detached) LCD bring-up + start screen, then original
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
  char b[64];
  cyc_init();
  snprintf(b, sizeof b, "\r\n[wbc-lcd] v16 stage %d, frame buffer 0x%08lx\r\n", WBC_LCD_STAGE,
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
  (void)lcd_bringup; (void)fault_report_install; (void)iac_start; (void)iac_stop; (void)draw_static; (void)draw_waiting; (void)delay_ms;
#else
  char b[64];
  snprintf(b, sizeof b, "[wbc-lcd] A debugger detached, waiting %u ms\r\n", (unsigned)WBC_LCD_DETACH_WAIT_MS);
  crumb(b);
  delay_ms(WBC_LCD_DETACH_WAIT_MS);
  fault_report_install();
  (void)iac_start; (void)iac_stop;   /* v15: illegal-access reporting off (fewer moving parts) */
  memset((void *)WBC_FB_ADDR, 0, SCR_W * SCR_H * 2);
  lcd_ok = 1;                       /* draw into the frame buffer before the panel lights up */
  draw_static();
  draw_waiting();
  fb_flush();
  int ok = lcd_bringup();
  delay_ms(100);                    /* let the LTDC fetch a few frames while illegal accesses are still reported */
  if (!ok)
  {
    lcd_ok = 0;
    return;
  }
  cyc_init();                       /* the debugger may have cleared DEMCR.TRCENA when it detached */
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

/* ------------------------------------------------------------------ hooks */
static void before_inference(stai_network *net)
{
  stai_ptr in[4] = {0};
  stai_size nin = 4;
  if (stai_network_get_inputs(net, in, &nin) != STAI_SUCCESS || nin < 1 || in[0] == NULL)
    return;
  cyc_init();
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
  wbc_lcd_early();
}

/* main.c:134 calls aiValidationInit(); n6_loader's gdb stops there, detaches and quits, so this runs without
 * the debugger attached. */
/* declared as int so the wrapper is correct whether the middleware returns int or void (main.c ignores it) */
extern int __real_aiValidationInit(void);
int __wrap_aiValidationInit(void)
{
  wbc_lcd_late();
  return __real_aiValidationInit();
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
