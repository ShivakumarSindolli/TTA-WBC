#
# WBC dashboard (v17). Included ONLY by the fw_dash copy: fw_dash/.../NPU_Validation/armgcc/mk/N6-DK.mk
# (scripts/wbc/dash/setup_dash_project.sh). fw/ and fw_lcd/ never see this file.
# N6-DK-USB includes N6-DK.mk too, so the dashboard is in both the UART and the USB1 build.
#
WBC_DASH_DIR = $(PROJECT_PATH)/WBC_DASH
WBC_LCD_DIR = $(PROJECT_PATH)/WBC_LCD
# touch coordinate fix-up if taps land in the wrong place: bit0 swap x/y, bit1 mirror x, bit2 mirror y
WBC_TOUCH_SWAP ?= 0
C_DEFS += -DHAL_LTDC_MODULE_ENABLED -DHAL_DMA2D_MODULE_ENABLED -DWBC_LCD_DEMO -DWBC_LCD_STAGE=2 -DWBC_LCD_CLK=1 \
          -DWBC_TOUCH_SWAP=$(WBC_TOUCH_SWAP)
C_INCLUDES := -I$(WBC_DASH_DIR) -I$(WBC_LCD_DIR)/hal -I$(WBC_LCD_DIR)/fonts -I$(BSP_PATH)/Components/Common $(C_INCLUDES)

APP_SOURCES += $(WBC_DASH_DIR)/wbc_dash.c
DRIVER_SOURCES += $(DK_DRIVER_PATH)/stm32n6570_discovery_lcd.c
DRIVER_SOURCES += $(WBC_LCD_DIR)/hal/stm32n6xx_hal_ltdc.c
DRIVER_SOURCES += $(WBC_LCD_DIR)/hal/stm32n6xx_hal_dma2d.c

# The Makefile sets LDFLAGS_OTHERS after this file is read, so keep its two original options and add the hooks.
override LDFLAGS_OTHERS = -Wl,--wrap=malloc --verbose \
  -Wl,--wrap=set_clk_sleep_mode \
  -Wl,--wrap=aiValidationInit \
  -Wl,--wrap=stai_network_run \
  -Wl,--wrap=stai_ext_network_run_continue \
  -Wl,--wrap=HAL_IncTick
