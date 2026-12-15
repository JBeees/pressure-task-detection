/*
 * HRV capture firmware for the Seeed Studio XIAO 60GHz mmWave Human Breathing
 * and Heartbeat Sensor (MR60BHA2) + XIAO ESP32-C6.
 *
 * Same sensor wiring and frame parser as the HB project, but tuned for
 * beat-to-beat (HRV) work instead of a live dashboard:
 *
 *   - every frame is stamped with esp_timer (microseconds) the moment it is
 *     parsed, and the UART is polled with a 1-tick (1 ms) timeout, so frame
 *     timestamps carry ~1-2 ms of jitter instead of the ~100 ms batching that
 *     a 100 ms read timeout produces;
 *   - output is one machine-readable CSV line per frame (no ESP_LOG prefix)
 *     so the host recorder can parse it cheaply and keep the device clock.
 *
 * Wiring: GPIO16 = TX -> sensor RX, GPIO17 = RX <- sensor TX, 8N1 at MMWAVE_BAUD.
 * Console: native USB-C (USB-Serial-JTAG), see sdkconfig.defaults.
 *
 * Frame protocol (Seeed mmWave):
 *   byte 0      : SOF  = 0x01
 *   byte 1..2   : id    (big-endian)
 *   byte 3..4   : len   (big-endian) = payload length
 *   byte 5..6   : type  (big-endian)
 *   byte 7      : header checksum = ~(XOR of bytes 0..6)
 *   byte 8..    : payload (len bytes, floats are little-endian)
 *   byte 8+len  : payload checksum = ~(XOR of payload bytes)
 *
 * Output lines (t_us = esp_timer_get_time() when the frame was parsed):
 *   PH,<t_us>,<id>,<total>,<breath>,<heart>    phase frame (~15.7 Hz)
 *   HR,<t_us>,<id>,<bpm>                        sensor heart rate
 *   BR,<t_us>,<id>,<rpm>                        sensor breath rate
 *   DI,<t_us>,<id>,<flag>,<cm>                  target distance
 *   ST,<t_us>,<frames_ok>,<checksum_errors>     stats, every 5 s
 *   TX,<t_us>,<name>                            a host command was sent to the radar
 *   RW,<t_us>,<id>,<type>,<len>,<hex payload>   any other report type, raw
 *                                               (RAW_UNKNOWN_FRAMES = 1), so
 *                                               the undocumented reports can be
 *                                               studied on the host
 */

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "driver/uart.h"
#include "driver/gpio.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#define MMWAVE_UART_PORT   UART_NUM_1   /* GPIO matrix routes it to the pins below */
#define MMWAVE_TXD_PIN     16           /* XIAO D6 / U0TXD -> sensor RX            */
#define MMWAVE_RXD_PIN     17           /* XIAO D7 / U0RXD <- sensor TX            */
/* Radar application UART rate. The stock Seeed v1.6.12 application runs at
 * 115200; the radar on this kit was flashed (2026-10-14) with the one-byte
 * akkauppi/mr60bha2-internals patch (SHA-256 023cb696...) that runs it at
 * 460800 so collection mode reaches ~14 frames/s. Set back to 115200 if the
 * official image is restored. */
#ifndef MMWAVE_BAUD
#define MMWAVE_BAUD        460800
#endif

#define SOF_BYTE           0x01
#define FRAME_HEADER_SIZE  8            /* SOF + id(2) + len(2) + type(2) + cksum  */
#define RX_RING_SIZE       8192         /* collection frames are 1,033 bytes      */
#define ACCUM_SIZE         4096
#define MAX_PAYLOAD        2048

#define STATS_PERIOD_US    5000000LL

/* 1: print report types not handled below as RW lines (hex payload).
 * Host parsers ignore RW, so recording still works with this on. */
#define RAW_UNKNOWN_FRAMES 1

/* MR60BHA2 report types */
#define TYPE_HEART_BREATH_PHASE     0x0A13   /* 3x float: total, breath, heart     */
#define TYPE_BREATH_RATE            0x0A14   /* 1x float: breaths per minute       */
#define TYPE_HEART_RATE             0x0A15   /* 1x float: beats per minute         */
#define TYPE_HEART_BREATH_DISTANCE  0x0A16   /* uint32 flag + 1x float: distance   */

static uint32_t s_frames_ok;
static uint32_t s_checksum_errors;

/* ~(XOR of all bytes) -- matches the Seeed reference implementation. */
static uint8_t calc_checksum(const uint8_t *data, size_t len)
{
    uint8_t cksum = 0;
    for (size_t i = 0; i < len; i++) {
        cksum ^= data[i];
    }
    return (uint8_t)~cksum;
}

static float read_le_float(const uint8_t *p)
{
    float f;
    memcpy(&f, p, sizeof(f));   /* ESP32-C6 is little-endian, payload is too */
    return f;
}

static uint32_t read_le_u32(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static void handle_frame(int64_t t_us, uint16_t id, uint16_t type,
                         const uint8_t *payload, uint16_t len)
{
    switch (type) {
    case TYPE_HEART_BREATH_PHASE:
        if (len >= 12) {
            printf("PH,%" PRId64 ",%u,%.6g,%.6g,%.6g\n", t_us, (unsigned)id,
                   read_le_float(payload), read_le_float(payload + 4),
                   read_le_float(payload + 8));
        }
        break;

    case TYPE_HEART_RATE:
        if (len >= 4) {
            printf("HR,%" PRId64 ",%u,%.2f\n", t_us, (unsigned)id, read_le_float(payload));
        }
        break;

    case TYPE_BREATH_RATE:
        if (len >= 4) {
            printf("BR,%" PRId64 ",%u,%.2f\n", t_us, (unsigned)id, read_le_float(payload));
        }
        break;

    case TYPE_HEART_BREATH_DISTANCE:
        if (len >= 8) {
            printf("DI,%" PRId64 ",%u,%" PRIu32 ",%.2f\n", t_us, (unsigned)id,
                   read_le_u32(payload), read_le_float(payload + 4));
        }
        break;

    default:
#if RAW_UNKNOWN_FRAMES
        /* Other reports (point cloud, presence, firmware...): dump raw. */
        {
            static char hex[2 * MAX_PAYLOAD + 2];
            static const char digits[] = "0123456789ABCDEF";
            for (uint16_t i = 0; i < len; i++) {
                hex[2 * i] = digits[payload[i] >> 4];
                hex[2 * i + 1] = digits[payload[i] & 0x0F];
            }
            hex[2 * len] = '\n';
            printf("RW,%" PRId64 ",%u,%04X,%u,", t_us, (unsigned)id, (unsigned)type, (unsigned)len);
            fwrite(hex, 1, 2 * len + 1, stdout);
        }
#endif
        break;
    }
}

/*
 * Parse as many complete frames as possible out of buf, return the number of
 * bytes that were consumed (and may be discarded from the front of buf).
 */
static size_t parse_frames(const uint8_t *buf, size_t buf_len, int64_t t_us)
{
    size_t pos = 0;

    while (buf_len - pos >= FRAME_HEADER_SIZE) {
        /* Resync: skip until we land on a SOF byte. */
        if (buf[pos] != SOF_BYTE) {
            pos++;
            continue;
        }

        const uint8_t *hdr = &buf[pos];

        /* Validate header checksum (bytes 0..6). */
        if (hdr[7] != calc_checksum(hdr, FRAME_HEADER_SIZE - 1)) {
            pos++;          /* false SOF, slide forward and try again */
            continue;
        }

        uint16_t id   = ((uint16_t)hdr[1] << 8) | hdr[2];
        uint16_t len  = ((uint16_t)hdr[3] << 8) | hdr[4];
        uint16_t type = ((uint16_t)hdr[5] << 8) | hdr[6];

        if (len > MAX_PAYLOAD) {    /* implausible length -> treat SOF as bogus */
            pos++;
            continue;
        }

        size_t frame_size = FRAME_HEADER_SIZE + len + 1;   /* +1 data checksum */
        if (buf_len - pos < frame_size) {
            break;          /* wait for the rest of the frame to arrive */
        }

        const uint8_t *payload  = hdr + FRAME_HEADER_SIZE;
        uint8_t data_cksum      = payload[len];

        if (data_cksum == calc_checksum(payload, len)) {
            s_frames_ok++;
            handle_frame(t_us, id, type, payload, len);
            pos += frame_size;
        } else {
            s_checksum_errors++;
            pos++;          /* corrupt frame, resync from next byte */
        }
    }

    return pos;
}

/*
 * Host -> radar commands. Only these three fixed frames can ever be sent
 * (allowlist), so a typo or a stray byte on the USB link cannot turn into an
 * arbitrary radar command such as 0x3000 (enter bootloader).
 * Source: github.com/akkauppi/mr60bha2-internals (stock v1.6.12 app):
 *   CMD,VER  version query          -> radar answers type 0xFFFF, 4 bytes
 *   CMD,ON   enable collection mode -> types 0x0A32 / 0x0A34 (RAM flag only)
 *   CMD,OFF  disable collection mode
 */
static const struct {
    const char *name;
    uint8_t frame[8];
} s_commands[] = {
    { "VER", { 0x01, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFE } },
    { "ON",  { 0x01, 0x00, 0x00, 0x00, 0x00, 0x0A, 0x14, 0xE0 } },
    { "OFF", { 0x01, 0x00, 0x00, 0x00, 0x00, 0x0A, 0x15, 0xE1 } },
};

static void handle_host_line(const char *line)
{
    if (strncmp(line, "CMD,", 4) == 0) {
        for (size_t i = 0; i < sizeof(s_commands) / sizeof(s_commands[0]); i++) {
            if (strcmp(line + 4, s_commands[i].name) == 0) {
                uart_write_bytes(MMWAVE_UART_PORT, s_commands[i].frame, sizeof(s_commands[i].frame));
                printf("TX,%" PRId64 ",%s\n", esp_timer_get_time(), s_commands[i].name);
                return;
            }
        }
    }
    printf("# rejected host line '%s' (allowed: CMD,VER CMD,ON CMD,OFF)\n", line);
}

static void poll_host(void)
{
    static char line[32];
    static size_t n;
    uint8_t c;
    while (usb_serial_jtag_read_bytes(&c, 1, 0) == 1) {
        if (c == '\r') {
            continue;
        }
        if (c == '\n') {
            line[n] = '\0';
            if (n) {
                handle_host_line(line);
            }
            n = 0;
        } else if (n < sizeof(line) - 1) {
            line[n++] = (char)c;
        }
    }
}

static void mmwave_init(void)
{
    const uart_config_t cfg = {
        .baud_rate  = MMWAVE_BAUD,
        .data_bits  = UART_DATA_8_BITS,
        .parity     = UART_PARITY_DISABLE,
        .stop_bits  = UART_STOP_BITS_1,
        .flow_ctrl  = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };

    ESP_ERROR_CHECK(uart_driver_install(MMWAVE_UART_PORT, RX_RING_SIZE, 0, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_param_config(MMWAVE_UART_PORT, &cfg));
    ESP_ERROR_CHECK(uart_set_pin(MMWAVE_UART_PORT, MMWAVE_TXD_PIN, MMWAVE_RXD_PIN,
                                 UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));
}

void app_main(void)
{
    usb_serial_jtag_driver_config_t usb_cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    usb_cfg.tx_buffer_size = 8192;
    usb_cfg.rx_buffer_size = 256;
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&usb_cfg));
    usb_serial_jtag_vfs_use_driver();      /* printf through the buffered driver */
    mmwave_init();
    printf("# HRV-radar MR60BHA2 capture, UART%d RX=GPIO%d TX=GPIO%d @ %d baud\n",
           MMWAVE_UART_PORT, MMWAVE_RXD_PIN, MMWAVE_TXD_PIN, MMWAVE_BAUD);

    static uint8_t accum[ACCUM_SIZE];
    size_t accum_len = 0;
    int64_t next_stats_us = esp_timer_get_time() + STATS_PERIOD_US;

    uint8_t rx[512];

    while (1) {
        /* 1-tick timeout (1 ms with CONFIG_FREERTOS_HZ=1000): return as soon
         * as the UART driver has handed over a frame instead of batching. */
        poll_host();
        int n = uart_read_bytes(MMWAVE_UART_PORT, rx, sizeof(rx), 1);
        int64_t now_us = esp_timer_get_time();

        if (now_us >= next_stats_us) {
            printf("ST,%" PRId64 ",%" PRIu32 ",%" PRIu32 "\n",
                   now_us, s_frames_ok, s_checksum_errors);
            next_stats_us += STATS_PERIOD_US;
        }

        if (n <= 0) {
            continue;
        }

        /* Append to the accumulator, dropping the oldest data if it overflows
         * (only happens if we never find a valid frame). */
        if (accum_len + (size_t)n > ACCUM_SIZE) {
            size_t drop = accum_len + (size_t)n - ACCUM_SIZE;
            if (drop > accum_len) {
                drop = accum_len;
            }
            memmove(accum, accum + drop, accum_len - drop);
            accum_len -= drop;
        }
        memcpy(accum + accum_len, rx, n);
        accum_len += n;

        size_t consumed = parse_frames(accum, accum_len, now_us);
        if (consumed > 0) {
            memmove(accum, accum + consumed, accum_len - consumed);
            accum_len -= consumed;
        }
    }
}
