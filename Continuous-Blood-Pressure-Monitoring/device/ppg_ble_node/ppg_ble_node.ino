/* ============================================================================
 * ppg_ble_node.ino -- the clip: MAX30102 + Seeed XIAO ESP32-S3, over Bluetooth.
 *
 * Arduino IDE:  board "XIAO_ESP32S3", esp32 core 3.x or 4.x (compiles on 3.3.13
 *               and 4.0.0: ble_link.h picks the right Bluetooth library)
 *               Tools > USB CDC On Boot: Enabled     (Serial over USB)
 *               Tools > PSRAM: OPI PSRAM             (optional: bigger queue,
 *                                                    readings up to 60 s)
 *               No extra libraries: BLE, Wire, Preferences ship with the core.
 *
 * WIRING (unchanged from ppg_dual_v2): VIN->3V3, GND->GND, SDA/SCL -> D9, D10
 * (either way round). Screw the antenna that came with the XIAO onto its
 * U.FL connector -- without it Bluetooth range is a few centimetres.
 *
 * READINGS ARE TAKEN ONLY WHILE A PHONE IS CONNECTED. Without one the sensor
 * stays off and the clip just advertises. The first reading starts 5 s after
 * the phone connects (or when the 2 min sleep ends, if that is later); a
 * reading in progress when the phone drops out is abandoned.
 * (MEASURE_ON_USB 1 would also count a computer on the USB port.)
 *
 * ONE CYCLE (defaults; the phone can change them, they are kept in flash)
 *
 *   sleep    120 s   sensor shut down (LEDs off); queued readings are sent
 *   warm-up   10 s   sensor on, LED current adapts; these samples are NOT
 *                    used (contact, LED current and blood volume still
 *                    changing). No settling test: always exactly 10 s.
 *   record    20 s   current frozen, 400 Hz red + IR (+1 s margin)
 *   process  <1 s    400 -> 100 Hz (scipy's exact filter), quick quality
 *                    checks, int16 packing, CRC -> queue -> phone
 *
 * So each reading is a 30 s window of which the last 20 s are kept and sent.
 * The board LED (GPIO21) blinks during the warm-up and stays on while
 * recording: keep the hand still from the first blink.
 *
 * NO LOST SAMPLES: the sensor's FIFO holds only 80 ms at 400 Hz. A separate
 * high-priority task empties it every 5 ms into a 2.5 s ring buffer, so
 * whatever loop() is doing cannot make it overflow. If a transfer is still
 * delayed, every lost sample is counted and its position is known
 * (sensor.h); a short gap (up to 14 samples, 35 ms) is filled by straight-
 * line interpolation so the timing stays exact, and the reading is kept.
 * Only a loss of unknown size, or more than 40 filled samples in one
 * reading, marks it "samples lost". Each reading reports its longest pause
 * between FIFO reads, the samples filled and the I2C errors (serial monitor,
 * and header max_gap_ms / repaired).
 *
 * Bluetooth protocol: protocol.h. Processing: dsp.h. Sensor: sensor.h.
 * Serial (115200): m = measure now, p = pause/resume, s = status, h = help.
 *
 * NOT A MEDICAL DEVICE. Research prototype only.
 * ==========================================================================*/

#include <Arduino.h>
#include <Wire.h>
#include <Preferences.h>
#include "esp_heap_caps.h"
#include "esp_mac.h"
#include "protocol.h"
#include "dsp.h"
#include "sensor.h"
#include "fifo_gap.h"
#include "ble_link.h"      // Bluetooth, for esp32 core 3.x and 4.x

#define FW_VERSION   "v3 rev6 2026-11-30  BLE node  red+IR 100 Hz  adc8192"
#define FW_MINOR     6
#define LED_PIN      21      // XIAO ESP32-S3 user LED, lit when LOW
#define BATT_ADC_PIN -1      // e.g. 1 (D0) with a 1:2 divider from BAT+; -1 = not wired
#define CPU_MHZ      80      // lowest that keeps Bluetooth running; saves power
#define NOMINAL_FS   400
#define MEASURE_ON_USB 0     // 1: also measure while a computer is on USB (off: phone only)
#define MAX_FILL_GAP   14    // longest counted gap (samples) that is filled in
#define MAX_FILL_TOTAL 40    // more filled samples than this in one reading: reading marked lost

using namespace proto;

// A command from the phone (CONTROL write), handed from the BLE task to loop().
// Declared up here: the Arduino IDE hoists function prototypes above the
// first function, so any type used in a signature must come before it.
struct CmdMsg { uint8_t len; uint8_t b[15]; };

// ============================================================================
//  Settings (kept in flash)
// ============================================================================
struct Config {
  uint16_t sleep_s = 120;
  uint8_t warmup_s = 10;       // dropped at the start of every reading
  uint8_t read_s = 20;         // kept and sent
};
Config cfg;
Preferences prefs;
uint8_t readMaxS = 30;         // 60 with PSRAM

void loadConfig() {
  prefs.begin("ppgnode", false);
  cfg.sleep_s = prefs.getUShort("sleep", cfg.sleep_s);
  cfg.warmup_s = prefs.getUChar("warm", cfg.warmup_s);          // new keys in rev4:
  cfg.read_s = prefs.getUChar("read20", cfg.read_s);           // older 30 s settings ignored
  if (cfg.read_s > readMaxS) cfg.read_s = readMaxS;
}
void saveConfig() {
  prefs.putUShort("sleep", cfg.sleep_s);
  prefs.putUChar("warm", cfg.warmup_s);
  prefs.putUChar("read20", cfg.read_s);
}
uint32_t nextReadingId() {     // survives reboots, so ids never repeat
  uint32_t id = prefs.getUInt("rid", 0) + 1;
  prefs.putUInt("rid", id);
  return id;
}

// ============================================================================
//  Buffers and the reading queue
// ============================================================================
bool havePsram = false;
size_t outCap = 0;                       // 100 Hz samples per channel
float *yRed = nullptr, *yIr = nullptr, *scratch = nullptr;
dsp::Decim4 decRed, decIr;
dsp::RawStats stRed, stIr;

void* bigAlloc(size_t bytes) {
  void* p = havePsram ? heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM) : nullptr;
  return p ? p : malloc(bytes);
}

struct Item { uint8_t* blob; size_t len; uint32_t id; uint32_t startMs; uint8_t sends; };
static const int QMAX_PSRAM = 64, QMAX_SRAM = 6;
Item queue_[QMAX_PSRAM];
int qLen = 0, qMax = QMAX_SRAM;
uint32_t droppedReadings = 0;

void enqueue(uint8_t* blob, size_t len, uint32_t id, uint32_t startMs) {
  if (qLen == qMax) {                    // full: the oldest goes
    free(queue_[0].blob);
    memmove(queue_, queue_ + 1, (qLen - 1) * sizeof(Item));
    qLen--; droppedReadings++;
  }
  queue_[qLen++] = {blob, len, id, startMs, 0};
}
int findItem(uint32_t id) {
  for (int i = 0; i < qLen; i++) if (queue_[i].id == id) return i;
  return -1;
}
void removeItem(int i) {
  free(queue_[i].blob);
  memmove(queue_ + i, queue_ + i + 1, (qLen - i - 1) * sizeof(Item));
  qLen--;
}

// ============================================================================
//  Time (the phone sends the date; until then readings carry t_start = 0)
// ============================================================================
bool timeSynced = false;
uint32_t syncEpoch = 0, syncMs = 0;
uint32_t nowUnix() { return timeSynced ? syncEpoch + (millis() - syncMs) / 1000 : 0; }

uint16_t batteryMv() {
#if BATT_ADC_PIN >= 0
  return (uint16_t)(analogReadMilliVolts(BATT_ADC_PIN) * 2);
#else
  return 0;
#endif
}

// ============================================================================
//  Bluetooth
// ============================================================================
QueueHandle_t cmdQueue;

// CONTROL write from the phone: runs on the Bluetooth task, so it only hands
// the bytes over to loop() through a queue.
void onControlWrite(const uint8_t* data, size_t len) {
  CmdMsg m;
  m.len = (uint8_t)min(len, sizeof(m.b));
  memcpy(m.b, data, m.len);
  if (m.len) xQueueSend(cmdQueue, &m, 0);
}

String deviceName() {
  uint8_t mac[6];
  esp_read_mac(mac, ESP_MAC_BT);
  char n[16];
  snprintf(n, sizeof(n), "PPG-BP-%02X%02X", mac[4], mac[5]);
  return String(n);
}

void updateInfo() {
  char j[520];
  snprintf(j, sizeof(j),
    "{\"fw\":\"%s\",\"format\":%u,\"sensor\":{\"part\":\"MAX30102\",\"adc_nA\":8192,"
    "\"fs_nominal\":400,\"pulse_us\":411,\"slots\":\"red,ir\",\"full_scale\":262143},"
    "\"decimation\":{\"factor\":4,\"filter\":\"scipy resample_poly(1,4) kaiser5 81 taps, "
    "padtype line\"},\"schedule\":{\"sleep_s\":%u,\"warmup_s\":%u,\"settle_min_s\":%u,"
    "\"read_s\":%u},\"read_max_s\":%u,\"only_when_connected\":true,\"measure_on_usb\":%s,\"psram\":%s,"
    "\"queue_capacity\":%d}",
    FW_VERSION, FORMAT_VERSION, cfg.sleep_s, cfg.warmup_s, cfg.warmup_s,
    cfg.read_s, readMaxS, MEASURE_ON_USB ? "true" : "false", havePsram ? "true" : "false", qMax);
  blelink::setInfo(j);
}

void setupBle() {
  cmdQueue = xQueueCreate(8, sizeof(CmdMsg));
  if (!blelink::begin(deviceName().c_str(), onControlWrite))
    Serial.println("!! Bluetooth did not start");
  updateInfo();
}

// ============================================================================
//  Measurement state machine
// ============================================================================
max3010x::Sensor sensor;

// ============================================================================
//  Sampler task: empties the sensor FIFO every 5 ms, whatever loop() is doing
// ============================================================================
// Runs on loop()'s core at a higher priority, so it pre-empts loop() even when
// loop() is stuck in a blocking call. Samples reach loop() through a ring
// buffer (single producer, single consumer, same core). All sensor I2C goes
// through i2cMutex, so the two tasks never interleave on the bus.
static const uint32_t RING_N = 1024;                 // 2.56 s at 400 Hz
static uint32_t ringRed[RING_N], ringIr[RING_N];
static uint8_t ringFlag[RING_N];                     // FR_FILLED / FR_BREAK, per frame
static volatile uint32_t ringHead = 0, ringTail = 0; // head: sampler, tail: loop()
static volatile uint32_t ringLost = 0;               // frames dropped: ring full
static volatile bool samplerOn = false;
static volatile uint32_t smpFrames = 0, smpFirstUs = 0, smpLastUs = 0, smpFramesFirst = 0,
                         smpFramesLast = 0, smpPrevUs = 0, smpMaxGapUs = 0, smpMaxBusUs = 0;
using fifogap::FR_FILLED;                             // interpolated frame
using fifogap::FR_BREAK;                              // a loss of unknown size just before this frame
static portMUX_TYPE smpMux = portMUX_INITIALIZER_UNLOCKED;
SemaphoreHandle_t i2cMutex = nullptr;

struct I2CLock {
  I2CLock() { xSemaphoreTake(i2cMutex, portMAX_DELAY); }
  ~I2CLock() { xSemaphoreGive(i2cMutex); }
};

// One frame into the ring; false when it is full (loop() stalled for 2.5 s).
struct RingPush {
  bool operator()(uint32_t r, uint32_t i, uint8_t flag) {
    uint32_t h = ringHead, nx = (h + 1) % RING_N;
    if (nx == ringTail) { ringLost = ringLost + 1; return false; }
    ringRed[h] = r; ringIr[h] = i; ringFlag[h] = flag;
    __sync_synchronize();                            // data before the index that publishes it
    ringHead = nx;
    return true;
  }
};
static RingPush ringPush;
static fifogap::Filler<RingPush> gapFill(MAX_FILL_GAP);   // sampler task only

void samplerTask(void*) {
  static uint32_t rb[32], ib[32];
  TickType_t wake = xTaskGetTickCount();
  for (;;) {
    vTaskDelayUntil(&wake, pdMS_TO_TICKS(5));
    if (!samplerOn) continue;
    max3010x::FifoRead fr;
    {
      I2CLock lock;
      if (!samplerOn) continue;                      // stopped while we waited
      fr = sensor.readFifo(rb, ib);
    }
    uint32_t now = micros();
    gapFill.poll(fr, rb, ib, ringPush);              // fills counted gaps, flags the rest
    portENTER_CRITICAL(&smpMux);
    if (smpPrevUs && now - smpPrevUs > smpMaxGapUs) smpMaxGapUs = now - smpPrevUs;
    if (fr.busUs > smpMaxBusUs) smpMaxBusUs = fr.busUs;
    smpPrevUs = now;
    int n = fr.frames + max(fr.lostBefore, 0);      // samples the sensor produced
    for (int g = 0; g < fr.ngap; g++) n += max(fr.gapLen[g], 0);
    if (n > 0) {                                     // the sample clock, from read times
      smpFrames = smpFrames + n;
      if (!smpFirstUs) { smpFirstUs = now; smpFramesFirst = smpFrames; }
      else { smpLastUs = now; smpFramesLast = smpFrames; }
    }
    portEXIT_CRITICAL(&smpMux);
  }
}

// Drop whatever is queued and restart the counters. Call with the I2C lock
// held, so no FIFO read is in flight.
void samplerReset() {
  ringTail = ringHead;
  gapFill.reset();
  portENTER_CRITICAL(&smpMux);
  ringLost = 0; smpFrames = 0; smpFirstUs = 0; smpLastUs = 0; smpFramesFirst = 0;
  smpFramesLast = 0; smpPrevUs = 0; smpMaxGapUs = 0; smpMaxBusUs = 0;
  portEXIT_CRITICAL(&smpMux);
}

void sensorOff() {                                   // stop sampling, LEDs off
  samplerOn = false;
  I2CLock lock;
  sensor.shutdown();
}

State state = ST_IDLE;
bool paused = false, measureNow = false;
uint32_t nextStartMs = 0, phaseStartMs = 0;
uint8_t lastReason = RSN_OK, lastHr = 0;
float lastPi = 0, lastDcIr = 0;
uint32_t lastId = 0;

// warm-up (state ST_SETTLING on the wire)
double accRed = 0, accIr = 0;
uint32_t accN = 0, lastTickMs = 0;
int noFingerRun = 0, noDataRun = 0;

// recording
uint32_t recTarget = 0, recFrames = 0, recDiscard = 0, recStartMs = 0, recStartUnix = 0;
uint32_t recFilled = 0, recBreaks = 0, recI2cErr0 = 0;   // in the kept part of the reading
uint16_t recWarmupS = 0, recExtraFlags = 0;

void setState(State s) { state = s; phaseStartMs = millis(); }

void scheduleNext() { nextStartMs = millis() + (uint32_t)cfg.sleep_s * 1000UL; }

void abortCycle(uint8_t reason) {
  sensorOff();
  lastReason = reason;
  Serial.printf("[%lu] reading skipped: reason %u\n", (unsigned long)(millis() / 1000), reason);
  scheduleNext();
  setState(paused ? ST_PAUSED : ST_IDLE);
}

// Nobody listening any more (phone gone, no computer on USB): drop the
// reading, and start again soon after someone is back.
void cancelReading() {
  sensorOff();
  nextStartMs = millis();
  Serial.printf("[%lu] phone disconnected: reading abandoned\n", (unsigned long)(millis() / 1000));
  setState(paused ? ST_PAUSED : ST_IDLE);
}

// A computer on the USB port counts as a listener: readings then also run
// without a phone, and the serial monitor shows them.
bool usbHost() {
#if MEASURE_ON_USB && ARDUINO_USB_CDC_ON_BOOT
  return (bool)Serial;
#else
  return false;
#endif
}
bool listening() { return blelink::connected() || usbHost(); }

void startWarmup() {
  measureNow = false;
  {
    I2CLock lock;
    if (!sensor.present && !sensor.begin()) { setState(ST_NO_SENSOR); return; }
    if (!sensor.wake()) { setState(ST_NO_SENSOR); return; }
    samplerReset();
  }
  samplerOn = true;
  accRed = accIr = 0; accN = 0; noFingerRun = noDataRun = 0;
  lastTickMs = millis();
  setState(ST_SETTLING);
  Serial.printf("[%lu] warm-up %u s\n", (unsigned long)(millis() / 1000), cfg.warmup_s);
}

void startRecording(uint16_t extraFlags) {
  recWarmupS = (uint16_t)((millis() - phaseStartMs) / 1000);
  recExtraFlags = extraFlags;
  // print BEFORE the recording starts: a USB serial write can wait for a host
  Serial.printf("[%lu] recording %u s (after a %u s warm-up)\n",
                (unsigned long)(millis() / 1000), cfg.read_s, recWarmupS);
  {
    I2CLock lock;
    sensor.flushFifo();                              // never looks full (sensor.h)
    samplerReset();
  }
  recDiscard = 100;                                  // 0.25 s after the freeze
  recFrames = 0;
  recFilled = recBreaks = 0;
  recI2cErr0 = sensor.i2cErrors;
  recTarget = ((uint32_t)cfg.read_s + 1) * NOMINAL_FS;   // +1 s margin
  if (recTarget / dsp::DECIM > outCap) recTarget = outCap * dsp::DECIM;
  decRed.begin(yRed, outCap);
  decIr.begin(yIr, outCap);
  stRed = dsp::RawStats();
  stIr = dsp::RawStats();
  recStartMs = millis();
  recStartUnix = nowUnix();
  setState(ST_RECORDING);
}

// One second of warm-up: LED current control, and a check that a finger is
// there. No settling test: recording starts when the warm-up time is up.
void warmupTick() {
  uint32_t elapsed = (millis() - phaseStartMs) / 1000;
  if (accN == 0) {                                   // no samples at all: wiring
    if (++noDataRun >= 3) { noDataRun = 0; I2CLock lock; sensor.configure(); }
    if (elapsed >= (uint32_t)cfg.warmup_s + 10) abortCycle(RSN_NO_SENSOR);
    return;
  }
  float dcRed = (float)(accRed / accN), dcIr = (float)(accIr / accN);
  accRed = accIr = 0; accN = 0;
  lastDcIr = dcIr;
  { I2CLock lock; sensor.agc(dcRed, dcIr); }         // may step the LED current
  noFingerRun = dcIr < dsp::NO_FINGER_DC ? noFingerRun + 1 : 0;
  if (elapsed >= 6 && noFingerRun >= 4) { abortCycle(RSN_NO_FINGER); return; }
  if (elapsed >= cfg.warmup_s) startRecording(0);
}

void finishRecording() {
  sensorOff();
  setState(ST_PROCESSING);
  uint32_t t0 = millis();
  portENTER_CRITICAL(&smpMux);
  uint32_t fA = smpFramesFirst, fB = smpFramesLast, uA = smpFirstUs, uB = smpLastUs, gapUs = smpMaxGapUs;
  uint32_t busUs = smpMaxBusUs;
  portEXIT_CRITICAL(&smpMux);
  float fsRaw = NOMINAL_FS;
  if (fB > fA && uB != uA) {
    fsRaw = (float)((double)(fB - fA) * 1e6 / (double)(uint32_t)(uB - uA));
    if (fsRaw < 300 || fsRaw > 500) fsRaw = NOMINAL_FS;
  }
  uint32_t i2cErr = sensor.i2cErrors - recI2cErr0;
  bool lost = recBreaks > 0 || recFilled > MAX_FILL_TOTAL;
  size_t n = decIr.finish();
  decRed.finish();
  dsp::Checks c = dsp::quickChecks(yIr, n, fsRaw / dsp::DECIM, (float)stIr.mean(), scratch);

  dsp::ReadingInfo ri;
  ri.id = nextReadingId();
  ri.t_start = recStartUnix;
  ri.uptime_s = recStartMs / 1000;
  ri.fs_raw = fsRaw;
  ri.settle_s = recWarmupS;                          // header: seconds dropped before the reading
  ri.batt_mv = batteryMv();
  ri.fifo_ovf = (uint16_t)min<uint32_t>(recBreaks, 65535);
  ri.repaired = (uint16_t)min<uint32_t>(recFilled, 65535);
  ri.extra_flags = recExtraFlags | (lost ? F_FIFO_LOST : 0);
  ri.max_gap_ms = (uint16_t)min<uint32_t>(gapUs / 1000, 65535);
  ri.led_red = sensor.paRed;
  ri.led_ir = sensor.paIr;

  size_t len = blobSize((uint16_t)n);
  uint8_t* blob = (uint8_t*)bigAlloc(len);
  if (blob && dsp::buildBlob(ri, stRed, stIr, yRed, decRed.base(), yIr, decIr.base(),
                             n, c, blob, len)) {
    enqueue(blob, len, ri.id, recStartMs);
    lastReason = blob[O_REASON];
    lastId = ri.id;
  } else {
    if (blob) free(blob);
    Serial.println("!! out of memory for the reading");
  }
  lastHr = (uint8_t)constrain(lroundf(c.hr_bpm), 0, 255);
  lastPi = c.pi_pct;
  Serial.printf("[%lu] reading #%lu: %u samples @ %.2f Hz, DC %.0f, PI %.2f%%, HR %.0f, "
                "regularity %.2f, drift %+.1f%%/min, flags 0x%03X, %lu ms, queue %d\n",
                (unsigned long)(millis() / 1000), (unsigned long)ri.id, (unsigned)n,
                fsRaw / dsp::DECIM, stIr.mean(), c.pi_pct, c.hr_bpm, c.periodicity,
                stIr.driftPctPerMin(fsRaw), blob ? proto::get16(blob + O_FLAGS) : 0,
                (unsigned long)(millis() - t0), qLen);
  Serial.printf("    sampling: %s | longest pause between sensor reads %u ms (limit 80) | "
                "longest I2C poll %.1f ms | I2C errors %lu | samples filled %lu | "
                "unrecoverable breaks %lu\n",
                lost ? "SAMPLES LOST" : (recFilled ? "ok (short gaps filled)" : "ok"),
                ri.max_gap_ms, busUs / 1000.0f, (unsigned long)i2cErr, (unsigned long)recFilled,
                (unsigned long)recBreaks);
  scheduleNext();
  setState(paused ? ST_PAUSED : ST_IDLE);
}

// Takes the samples the sampler task queued: 1-s sums during the warm-up,
// the reading itself while recording.
void pumpSensor() {
  while (ringTail != ringHead) {
    __sync_synchronize();                            // index before the data it publishes
    uint32_t t = ringTail;
    uint32_t r = ringRed[t], i = ringIr[t];
    uint8_t fl = ringFlag[t];
    ringTail = (t + 1) % RING_N;
    if (state == ST_SETTLING) { accRed += r; accIr += i; accN++; continue; }
    if (state != ST_RECORDING) continue;
    if (recDiscard) { recDiscard--; continue; }
    if (fl & FR_FILLED) recFilled++;
    if (fl & FR_BREAK) recBreaks++;
    decRed.push(r); decIr.push(i);
    stRed.push(r); stIr.push(i);
    if (++recFrames >= recTarget) { finishRecording(); return; }
  }
}

// ============================================================================
//  Sending queued readings (non-blocking: one chunk per loop pass)
// ============================================================================
struct Tx {
  bool active = false, waitAck = false;
  uint32_t id = 0, lastMs = 0, ackDeadline = 0, quietUntil = 0;
  uint16_t chunk = 0, total = 0, payload = 0, paceMs = 6;
} tx;
uint8_t txBuf[512];

void senderTick() {
  if (!blelink::connected() || state == ST_RECORDING) return;   // radio quiet while measuring
  uint32_t now = millis();
  if ((int32_t)(now - tx.quietUntil) < 0) return;
  if (tx.waitAck) {
    if ((int32_t)(now - tx.ackDeadline) < 0) return;
    tx.waitAck = false;                                   // no ACK: try again later
  }
  if (!tx.active) {
    int qi = -1;
    for (int i = 0; i < qLen; i++) if (queue_[i].sends < 3) { qi = i; break; }
    if (qi < 0) return;
    uint16_t mtu = blelink::peerMtu();
    if (mtu < 23) mtu = 23;
    if (mtu > sizeof(txBuf) + 3) mtu = sizeof(txBuf) + 3;
    tx.payload = mtu - 3 - CHUNK_HDR;
    Item& it = queue_[qi];
    dsp::finalizeBlob(it.blob, it.len, (now - it.startMs) / 1000);
    tx.total = (uint16_t)((it.len + tx.payload - 1) / tx.payload);
    tx.chunk = 0; tx.id = it.id; tx.active = true;
  }
  if (now - tx.lastMs < tx.paceMs) return;
  int qi = findItem(tx.id);
  if (qi < 0) { tx.active = false; return; }              // acked or cleared meanwhile
  Item& it = queue_[qi];
  size_t off = (size_t)tx.chunk * tx.payload;
  size_t len = min((size_t)tx.payload, it.len - off);
  put16(txBuf, (uint16_t)(it.id & 0xFFFF));
  put16(txBuf + 2, tx.chunk);
  put16(txBuf + 4, tx.total);
  memcpy(txBuf + CHUNK_HDR, it.blob + off, len);
  blelink::SendResult r = blelink::sendData(txBuf, CHUNK_HDR + len);
  tx.lastMs = now;
  if (r == blelink::NOT_LISTENING) {
    tx.active = false; tx.quietUntil = now + 1000;        // phone not listening yet
    return;
  }
  if (r == blelink::BUSY) {
    tx.paceMs = min<uint16_t>(tx.paceMs * 2, 80);         // stack busy: back off, retry
    return;
  }
  if (tx.paceMs > 6) tx.paceMs--;
  if (++tx.chunk >= tx.total) {
    tx.active = false;
    it.sends++;
    tx.waitAck = true;
    tx.ackDeadline = now + 8000;
  }
}

// ============================================================================
//  Status, commands, LED
// ============================================================================
uint16_t phaseSeconds() { return (uint16_t)((millis() - phaseStartMs) / 1000); }
uint16_t secondsToNext() {
  uint32_t now = millis();
  switch (state) {
    case ST_IDLE: return (int32_t)(nextStartMs - now) > 0 ? (nextStartMs - now) / 1000 : 0;
    case ST_SETTLING: return phaseSeconds() < cfg.warmup_s ? cfg.warmup_s - phaseSeconds() : 0;
    case ST_RECORDING: return phaseSeconds() < cfg.read_s + 1 ? cfg.read_s + 1 - phaseSeconds() : 0;
    default: return 0;
  }
}

void updateStatus(bool notify) {
  uint8_t b[STATUS_LEN] = {0};
  b[S_STATE] = state;
  b[S_REASON] = lastReason;
  put16(b + S_NEXT_S, secondsToNext());
  b[S_QUEUE] = (uint8_t)min(qLen, 255);
  b[S_FLAGS] = (timeSynced ? SF_TIME_SYNCED : 0) | (paused ? SF_PAUSED : 0) |
               (havePsram ? SF_PSRAM : 0) | (tx.active ? SF_SENDING : 0);
  put16(b + S_DC_IR_DIV4, (uint16_t)min(lastDcIr / 4.0f, 65535.0f));
  b[S_SETTLE_S] = (uint8_t)min<uint16_t>(phaseSeconds(), 255);
  b[S_HR] = lastHr;
  put16(b + S_PI_X100, (uint16_t)min(lastPi * 100.0f, 65535.0f));
  put32(b + S_LAST_ID, lastId);
  put16(b + S_BATT_MV, batteryMv());
  b[S_FW] = FW_MINOR;
  blelink::setStatus(b, STATUS_LEN, notify);
}

uint32_t identifyUntil = 0;

void handleCmd(const CmdMsg& m) {
  switch (m.b[0]) {
    case CMD_MEASURE_NOW:
      if (state == ST_IDLE || state == ST_PAUSED) measureNow = true;
      break;
    case CMD_SET_SCHEDULE:            // [op, sleep u16, warm-up u8, (unused) u8, read u8]
      if (m.len >= 6) {
        cfg.sleep_s = constrain(get16(m.b + 1), 10, 3600);
        cfg.warmup_s = constrain(m.b[3], 5, 60);
        cfg.read_s = constrain(m.b[5], 20, readMaxS);
        saveConfig(); updateInfo();
        if (state == ST_IDLE) scheduleNext();
        Serial.printf("schedule: sleep %u s, warm-up %u s, read %u s\n",
                      cfg.sleep_s, cfg.warmup_s, cfg.read_s);
      }
      break;
    case CMD_SET_TIME:
      if (m.len >= 5) { syncEpoch = get32(m.b + 1); syncMs = millis(); timeSynced = true; }
      break;
    case CMD_ACK:
      if (m.len >= 5) {
        uint32_t id = get32(m.b + 1);
        int i = findItem(id);
        if (i >= 0) removeItem(i);
        if (tx.id == id) { tx.waitAck = false; tx.active = false; }
      }
      break;
    case CMD_RESEND_ALL:
      for (int i = 0; i < qLen; i++) queue_[i].sends = 0;
      tx.waitAck = false;
      break;
    case CMD_PAUSE:
      paused = true;
      if (state == ST_SETTLING || state == ST_RECORDING) sensorOff();
      setState(ST_PAUSED);
      break;
    case CMD_RESUME:
      paused = false;
      if (state == ST_PAUSED) { setState(ST_IDLE); nextStartMs = millis() + 2000; }
      break;
    case CMD_CLEAR_QUEUE:
      while (qLen) removeItem(qLen - 1);
      tx.active = tx.waitAck = false;
      break;
    case CMD_IDENTIFY:
      identifyUntil = millis() + 3000;
      break;
  }
  updateStatus(true);
}

void ledUpdate() {
  uint32_t now = millis();
  bool on;
  if ((int32_t)(identifyUntil - now) > 0) on = (now / 125) % 2;
  else if (state == ST_RECORDING) on = true;
  else if (state == ST_SETTLING) on = (now / 500) % 2;
  else if (state == ST_NO_SENSOR) on = (now / 100) % 10 == 0;
  else on = false;
  digitalWrite(LED_PIN, on ? LOW : HIGH);
}

void printStatus() {
  static const char* names[] = {"idle", "warm-up", "recording", "processing", "paused", "no sensor"};
  Serial.printf("state %s%s | next %u s | queue %d (dropped %lu) | BLE %s | USB %s | time %s | "
                "LED red 0x%02X ir 0x%02X | DC ir %.0f | I2C errors %lu\n",
                names[state], listening() ? "" : " (waiting for a phone or a computer)", secondsToNext(), qLen,
                (unsigned long)droppedReadings, blelink::connected() ? "connected" : "advertising",
                usbHost() ? "computer" : "-", timeSynced ? "synced" : "not set",
                sensor.paRed, sensor.paIr, lastDcIr, (unsigned long)sensor.i2cErrors);
}

void handleSerial() {
  if (!Serial.available()) return;
  switch (Serial.read()) {
    case 'm':
      if (!listening()) Serial.println("# readings start only while a phone is connected");
      else if (state == ST_IDLE || state == ST_PAUSED) { measureNow = true; Serial.println("# measuring now"); }
      else Serial.println("# a reading is already running");
      break;
    case 'p': { CmdMsg m{1, {paused ? (uint8_t)CMD_RESUME : (uint8_t)CMD_PAUSE}}; handleCmd(m); printStatus(); break; }
    case 's': printStatus(); break;
    case 'h':
      Serial.println("fw " FW_VERSION);
      Serial.println("  m measure now   p pause/resume   s status   h help");
      break;
  }
}

// ============================================================================
//  setup / loop
// ============================================================================
void setup() {
  setCpuFrequencyMhz(CPU_MHZ);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, HIGH);
  Serial.begin(115200);
#if ARDUINO_USB_CDC_ON_BOOT
  Serial.setTxTimeoutMs(0);     // never wait for a USB host that is not reading
#endif
  delay(500);
  i2cMutex = xSemaphoreCreateMutex();
  // priority 18: above everything else on this core (Bluetooth runs on the other one)
  xTaskCreatePinnedToCore(samplerTask, "sampler", 4096, nullptr, 18, nullptr, ARDUINO_RUNNING_CORE);
  Serial.println("\n=== PPG BLE node ===\nfw " FW_VERSION);

  havePsram = psramFound();
  readMaxS = havePsram ? 60 : 30;
  qMax = havePsram ? QMAX_PSRAM : QMAX_SRAM;
  outCap = ((size_t)readMaxS + 1) * (NOMINAL_FS / dsp::DECIM) + 16;
  yRed = (float*)bigAlloc(outCap * sizeof(float));
  yIr = (float*)bigAlloc(outCap * sizeof(float));
  scratch = (float*)bigAlloc(2 * outCap * sizeof(float));
  if (!yRed || !yIr || !scratch) Serial.println("!! could not allocate the reading buffers");
  loadConfig();
  Serial.printf("PSRAM %s, queue %d readings, schedule: sleep %u s, warm-up %u s, read %u s\n",
                havePsram ? "yes" : "no", qMax, cfg.sleep_s, cfg.warmup_s, cfg.read_s);

  if (sensor.begin()) {
    Serial.printf("MAX30102 found (SDA GPIO%u, SCL GPIO%u, part 0x%02X)\n",
                  sensor.sda, sensor.scl, sensor.partId());
    sensor.shutdown();
  } else {
    Serial.println("!! MAX30102 not found -- check VIN->3V3, GND, D9/D10");
  }

  setupBle();
  Serial.printf("Bluetooth: advertising as %s -- readings start once a phone connects%s\n",
                deviceName().c_str(), MEASURE_ON_USB ? " (or a computer is on USB)" : "");
  nextStartMs = millis();                         // due: starts 5 s after a phone connects
  setState(sensor.present ? ST_IDLE : ST_NO_SENSOR);
  updateStatus(false);
}

void loop() {
  uint32_t now = millis();

  // Bluetooth events (flags set by callbacks in the BLE task)
  if (blelink::takeConnectEvent()) {
    Serial.println("# phone connected");
    identifyUntil = now + 400;
    // a reading that fell due while no phone was there starts 5 s from now
    if ((int32_t)(nextStartMs - now) < 5000) nextStartMs = now + 5000;
  }
  if (blelink::takeDisconnectEvent()) {
    tx.active = tx.waitAck = false;
    for (int i = 0; i < qLen; i++) queue_[i].sends = 0;
    Serial.println("# phone disconnected -- advertising; no readings until it is back");
    blelink::restartAdvertising();
  }
  const bool phone = listening();              // a phone, or a computer on USB
  static bool wasListening = false;
  if (phone && !wasListening && (int32_t)(nextStartMs - now) < 5000) nextStartMs = now + 5000;
  wasListening = phone;
  if (!phone && (state == ST_SETTLING || state == ST_RECORDING)) cancelReading();
  CmdMsg m;
  while (xQueueReceive(cmdQueue, &m, 0) == pdTRUE) handleCmd(m);
  handleSerial();

  // measurement
  switch (state) {
    case ST_IDLE:                     // only with a phone (or computer) listening
      if (phone && (measureNow || (int32_t)(now - nextStartMs) >= 0)) startWarmup();
      break;
    case ST_PAUSED:
      if (phone && measureNow) startWarmup();
      break;
    case ST_NO_SENSOR: {
      static uint32_t lastTry = 0;
      if (now - lastTry > 5000) {
        lastTry = now;
        I2CLock lock;
        if (sensor.begin()) { sensor.shutdown(); setState(paused ? ST_PAUSED : ST_IDLE); scheduleNext(); }
      }
      break;
    }
    case ST_SETTLING:
      pumpSensor();
      if (now - lastTickMs >= 1000) { lastTickMs += 1000; warmupTick(); }
      break;
    case ST_RECORDING:
      pumpSensor();
      break;
    default:
      break;
  }

  senderTick();

  static uint32_t lastStatus = 0;
  if (now - lastStatus >= 2000) { lastStatus = now; updateStatus(true); }
  ledUpdate();

  // FIFO holds 80 ms at 400 Hz: poll fast while the sensor runs, idle otherwise
  bool busy = state == ST_SETTLING || state == ST_RECORDING || tx.active;
  delay(busy ? 2 : 20);
}
