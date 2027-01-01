#
# WBC LCD demo additions. Included ONLY by the copy fw_lcd/.../NPU_Validation/armgcc/mk/N6-DK.mk
# (scripts/wbc/lcd/setup_lcd_project.sh appends the include line). fw/ never sees this file.
#
WBC_LCD_DIR = $(PROJECT_PATH)/WBC_LCD

C_DEFS += -DHAL_LTDC_MODULE_ENABLED -DHAL_DMA2D_MODULE_ENABLED -DWBC_LCD_DEMO
# our copies of the LTDC/DMA2D HAL headers (from STM32CubeN6, matching the .c files below) come first
C_INCLUDES := -I$(WBC_LCD_DIR) -I$(WBC_LCD_DIR)/hal -I$(WBC_LCD_DIR)/fonts -I$(BSP_PATH)/Components/Common $(C_INCLUDES)

APP_SOURCES += $(WBC_LCD_DIR)/wbc_lcd.c
APP_SOURCES += $(WBC_LCD_DIR)/fonts/font12.c
APP_SOURCES += $(WBC_LCD_DIR)/fonts/font16.c
APP_SOURCES += $(WBC_LCD_DIR)/fonts/font20.c
APP_SOURCES += $(WBC_LCD_DIR)/fonts/font24.c

DRIVER_SOURCES += $(DK_DRIVER_PATH)/stm32n6570_discovery_lcd.c
DRIVER_SOURCES += $(WBC_LCD_DIR)/hal/stm32n6xx_hal_ltdc.c
DRIVER_SOURCES += $(WBC_LCD_DIR)/hal/stm32n6xx_hal_dma2d.c

# The Makefile sets LDFLAGS_OTHERS after this file is read, so keep its two original options and add the hooks.
override LDFLAGS_OTHERS = -Wl,--wrap=malloc --verbose \
  -Wl,--wrap=set_clk_sleep_mode \
  -Wl,--wrap=stai_network_run \
  -Wl,--wrap=stai_ext_network_run_continue
