/* ============================================================================
 * protocol.h -- what goes over Bluetooth between the clip and the phone.
 *
 * Portable C++ (no Arduino headers), so the same definitions compile into the
 * firmware and into the host test that checks the encoder against the phone's
 * decoders. The phone side (ppg_phone.html, ppg_ble_receiver.py) mirrors
 * every number in this file -- change one, change all three.
 *
 * GATT SERVICE  "PPG-BP"                      (all values little-endian)
 *
 *   STATUS   read + notify   20 bytes        state, countdown, queue, last HR
 *   DATA     notify          chunks          one READING per burst of chunks
 *   CONTROL  write           1 opcode + args phone -> device commands
 *   INFO     read            JSON text       firmware, sensor settings, schedule
 *
 * A READING (one 30 s measurement) is a single binary blob:
 *
 *   [ header, HEADER_LEN bytes ][ int16 red[n] ][ int16 ir[n] ][ u32 crc32 ]
 *
 *   samples   100 Hz (sensor rate / 4), quantised exactly like the training
 *             data: value = q * scale + offset, per channel
 *   crc32     IEEE 802.3 / zlib, over everything before it
 *
 * The blob is sent as DATA notifications, each:
 *
 *   [ u16 reading_id & 0xFFFF ][ u16 chunk index ][ u16 chunk count ][ bytes ]
 *
 * and the phone answers CMD_ACK with the reading id once the CRC checks out.
 * Until then the reading stays in the device's queue and is sent again, so a
 * dropped connection never loses a measurement.
 * ==========================================================================*/
#pragma once
#include <stdint.h>
#include <stddef.h>

namespace proto {

// 128-bit UUIDs (random, project-specific)
#define PPG_SERVICE_UUID  "8f1d0001-6b7e-4c1a-9e55-2a4c3b9d7e10"
#define PPG_STATUS_UUID   "8f1d0002-6b7e-4c1a-9e55-2a4c3b9d7e10"
#define PPG_DATA_UUID     "8f1d0003-6b7e-4c1a-9e55-2a4c3b9d7e10"
#define PPG_CONTROL_UUID  "8f1d0004-6b7e-4c1a-9e55-2a4c3b9d7e10"
#define PPG_INFO_UUID     "8f1d0005-6b7e-4c1a-9e55-2a4c3b9d7e10"

static const uint32_t MAGIC = 0x31475050;     // bytes "PPG1"
static const uint8_t  FORMAT_VERSION = 1;
static const uint8_t  HEADER_LEN = 96;
static const uint8_t  CHUNK_HDR = 6;

// ---- device states (STATUS byte 0)
enum State : uint8_t {
  ST_IDLE = 0,        // sensor asleep, waiting for the next reading
  ST_SETTLING = 1,    // warm-up: sensor on, LED current adapting; fixed time, samples not used
  ST_RECORDING = 2,   // the 30 s reading (keep still)
  ST_PROCESSING = 3,  // filtering, checks, packing
  ST_PAUSED = 4,      // schedule paused by the phone
  ST_NO_SENSOR = 5,   // MAX30102 not answering on I2C
};

// ---- reading quality flags (header 'flags'); the device's quick pre-check.
// The phone runs the full quality gate (the same code the model was trained
// with) and has the final say; these give an instant plain-language answer.
enum Flag : uint16_t {
  F_NO_FINGER   = 1 << 0,
  F_CLIPPED     = 1 << 1,
  F_TOO_DARK    = 1 << 2,
  F_DRIFT       = 1 << 3,
  F_WEAK_PULSE  = 1 << 4,
  F_NO_RHYTHM   = 1 << 5,
  F_ARTIFACT    = 1 << 6,
  F_NOT_SETTLED = 1 << 7,
  F_FIFO_LOST   = 1 << 8,   // samples lost on the device and not recoverable: timing broken
};

// ---- primary reason (header 'reason', STATUS byte 1). Order = priority.
enum Reason : uint8_t {
  RSN_OK = 0, RSN_NO_FINGER = 1, RSN_FIFO_LOST = 2, RSN_CLIPPED = 3, RSN_TOO_DARK = 4,
  RSN_NOT_SETTLED = 5, RSN_DRIFT = 6, RSN_ARTIFACT = 7, RSN_NO_RHYTHM = 8,
  RSN_WEAK_PULSE = 9, RSN_SATURATED = 10, RSN_NO_SENSOR = 11,
};

inline uint8_t reasonFromFlags(uint16_t f) {
  if (f & F_NO_FINGER)   return RSN_NO_FINGER;
  if (f & F_FIFO_LOST)   return RSN_FIFO_LOST;
  if (f & F_CLIPPED)     return RSN_CLIPPED;
  if (f & F_TOO_DARK)    return RSN_TOO_DARK;
  if (f & F_NOT_SETTLED) return RSN_NOT_SETTLED;
  if (f & F_DRIFT)       return RSN_DRIFT;
  if (f & F_ARTIFACT)    return RSN_ARTIFACT;
  if (f & F_NO_RHYTHM)   return RSN_NO_RHYTHM;
  if (f & F_WEAK_PULSE)  return RSN_WEAK_PULSE;
  return RSN_OK;
}

// ---- CONTROL opcodes (phone -> device)
enum Cmd : uint8_t {
  CMD_MEASURE_NOW  = 0x01,  //                                  start a reading now
  CMD_SET_SCHEDULE = 0x02,  // u16 sleep_s, u8 warmup_s, u8 (unused), u8 read_s
  CMD_SET_TIME     = 0x03,  // u32 unix seconds (UTC)
  CMD_ACK          = 0x04,  // u32 reading_id: received and CRC ok, delete it
  CMD_RESEND_ALL   = 0x05,  //                                  send every queued reading again
  CMD_PAUSE        = 0x06,
  CMD_RESUME       = 0x07,
  CMD_CLEAR_QUEUE  = 0x08,
  CMD_IDENTIFY     = 0x09,  //                                  blink the board LED
};

// ---- header field offsets (bytes). Fixed layout, little-endian.
enum Off : uint8_t {
  O_MAGIC = 0, O_VERSION = 4, O_HDRLEN = 5, O_FLAGS = 6, O_ID = 8, O_TSTART = 12,
  O_AGE = 16, O_FS_OUT = 20, O_FS_RAW = 24, O_N = 28, O_NCH = 30, O_REASON = 31,
  O_RED_SCALE = 32, O_RED_OFF = 36, O_IR_SCALE = 40, O_IR_OFF = 44,
  O_DC_RED = 48, O_DC_IR = 52, O_PI_IR = 56, O_HR = 60, O_PERIODIC = 64,
  O_DRIFT = 68, O_ARTIFACT = 72, O_CLIP_IR = 76, O_CLIP_RED = 78,
  O_LED_RED = 80, O_LED_IR = 81, O_SETTLE_S = 82, O_BATT_MV = 84,
  O_FIFO_OVF = 86, O_UPTIME = 88,
  O_MAX_GAP_MS = 92,  // u16: longest pause between sensor FIFO reads while recording, ms
  O_REPAIRED = 94,    // u16 (rev6): samples filled in by interpolation (short, counted gaps)
};

// ---- STATUS layout (20 bytes, fits the smallest BLE packet)
enum StatusOff : uint8_t {
  S_STATE = 0, S_REASON = 1, S_NEXT_S = 2, S_QUEUE = 4, S_FLAGS = 5,
  S_DC_IR_DIV4 = 6, S_SETTLE_S = 8, S_HR = 9, S_PI_X100 = 10, S_LAST_ID = 12,
  S_BATT_MV = 16, S_FW = 18, S_RES = 19,
};
static const uint8_t STATUS_LEN = 20;
enum StatusFlag : uint8_t { SF_TIME_SYNCED = 1, SF_PAUSED = 2, SF_PSRAM = 4, SF_SENDING = 8 };

// ---- little-endian helpers (no alignment assumptions)
inline void put16(uint8_t* p, uint16_t v) { p[0] = v; p[1] = v >> 8; }
inline void put32(uint8_t* p, uint32_t v) { p[0] = v; p[1] = v >> 8; p[2] = v >> 16; p[3] = v >> 24; }
inline void putf(uint8_t* p, float f) { uint32_t v; __builtin_memcpy(&v, &f, 4); put32(p, v); }
inline uint16_t get16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
inline uint32_t get32(const uint8_t* p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

// CRC-32 (IEEE, reflected, poly 0xEDB88320) -- identical to zlib.crc32.
inline uint32_t crc32(const uint8_t* d, size_t n, uint32_t crc = 0) {
  crc = ~crc;
  for (size_t i = 0; i < n; i++) {
    crc ^= d[i];
    for (int k = 0; k < 8; k++) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
  }
  return ~crc;
}

inline size_t blobSize(uint16_t n) { return (size_t)HEADER_LEN + 4u * n + 4u; }

}  // namespace proto
