# This file was automatically generated for projects
# without default 'CMakeLists.txt' file.

FILE(GLOB_RECURSE app_sources ${CMAKE_SOURCE_DIR}/src/*.*)

# ESP-IDF 5.x split the old monolithic "driver" component, so the UART and GPIO
# headers main.c includes now come from their own components.
idf_component_register(
    SRCS ${app_sources}
    REQUIRES esp_driver_uart esp_driver_gpio esp_driver_usb_serial_jtag esp_timer
)
