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
 * ONE CYCLE (defaults; the phone can change them, they are kept in flash)
 *
 *   sleep    120 s   sensor shut down (LEDs off); queued readings are sent
 *   settle  until    sensor on, LED current adapts; recording starts as soon
 *           steady   as the baseline is flat -- however long that takes, no
 *                    fixed wait (same rule as ppg_record_v2: DC in 35k-210k
 *                    counts and drift <= 25 counts/s for 3 s in a row; about
 *                    8 s at the earliest); gives up at 60 s
 *   record    30 s   current frozen, 400 Hz red + IR (+1 s margin)
 *   process  <1 s    400 -> 100 Hz (scipy's exact filter), quick quality
 *                    checks, int16 packing, CRC -> queue -> phone
 *
 * The board LED (GPIO21) blinks while settling and stays on while recording:
 * keep the hand still while it is lit.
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
#include "ble_link.h"      // Bluetooth, for esp32 core 3.x and 4.x

#define FW_VERSION   "v3 rev3 2026-11-29  BLE node  red+IR 100 Hz  adc8192"
#define FW_MINOR     3
#define LED_PIN      21      // XIAO ESP32-S3 user LED, lit when LOW
#define BATT_ADC_PIN -1      // e.g. 1 (D0) with a 1:2 divider from BAT+; -1 = not wired
#define CPU_MHZ      80      // lowest that keeps Bluetooth running; saves power
#define NOMINAL_FS   400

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
  uint8_t settle_min_s = 0;    // optional extra wait; 0 = record as soon as steady
  uint8_t settle_max_s = 60;
  uint8_t read_s = 30;
};
Config cfg;
Preferences prefs;
uint8_t readMaxS = 30;         // 60 with PSRAM

void loadConfig() {
  prefs.begin("ppgnode", false);
  cfg.sleep_s = prefs.getUShort("sleep", cfg.sleep_s);
  cfg.settle_min_s = prefs.getUChar("smin0", cfg.settle_min_s);   // new key: ignore rev1's 15 s
  cfg.settle_max_s = prefs.getUChar("smax", cfg.settle_max_s);
  cfg.read_s = prefs.getUChar("read", cfg.read_s);
  if (cfg.read_s > readMaxS) cfg.read_s = readMaxS;
}
void saveConfig() {
  prefs.putUShort("sleep", cfg.sleep_s);
  prefs.putUChar("smin0", cfg.settle_min_s);
  prefs.putUChar("smax", cfg.settle_max_s);
  prefs.putUChar("read", cfg.read_s);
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
  char j[420];
  snprintf(j, sizeof(j),
    "{\"fw\":\"%s\",\"format\":%u,\"sensor\":{\"part\":\"MAX30102\",\"adc_nA\":8192,"
    "\"fs_nominal\":400,\"pulse_us\":411,\"slots\":\"red,ir\",\"full_scale\":262143},"
    "\"decimation\":{\"factor\":4,\"filter\":\"scipy resample_poly(1,4) kaiser5 81 taps, "
    "padtype line\"},\"schedule\":{\"sleep_s\":%u,\"settle_min_s\":%u,\"settle_max_s\":%u,"
    "\"read_s\":%u},\"read_max_s\":%u,\"psram\":%s,\"queue_capacity\":%d}",
    FW_VERSION, FORMAT_VERSION, cfg.sleep_s, cfg.settle_min_s, cfg.settle_max_s,
    cfg.read_s, readMaxS, havePsram ? "true" : "false", qMax);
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
State state = ST_IDLE;
bool paused = false, measureNow = false;
uint32_t nextStartMs = 0, phaseStartMs = 0;
uint8_t lastReason = RSN_OK, lastHr = 0;
float lastPi = 0, lastDcIr = 0;
uint32_t lastId = 0;

// settling
double accRed = 0, accIr = 0;
uint32_t accN = 0, lastTickMs = 0;
float histT[10], histDc[10];
int histN = 0, settledRun = 0, noFingerRun = 0, noDataRun = 0;

// recording
uint32_t recTarget = 0, recFrames = 0, recDiscard = 0, recStartMs = 0, recStartUnix = 0;
uint32_t tFirstUs = 0, tLastUs = 0, framesAtFirst = 0, framesAtLast = 0;
bool gotFirst = false;
uint16_t recSettleS = 0, recExtraFlags = 0;

void setState(State s) { state = s; phaseStartMs = millis(); }

void scheduleNext() { nextStartMs = millis() + (uint32_t)cfg.sleep_s * 1000UL; }

void abortCycle(uint8_t reason) {
  sensor.shutdown();
  lastReason = reason;
  Serial.printf("[%lu] reading skipped: reason %u\n", (unsigned long)(millis() / 1000), reason);
  scheduleNext();
  setState(paused ? ST_PAUSED : ST_IDLE);
}

void startSettling() {
  measureNow = false;
  if (!sensor.present && !sensor.begin()) { setState(ST_NO_SENSOR); return; }
  if (!sensor.wake()) { setState(ST_NO_SENSOR); return; }
  accRed = accIr = 0; accN = 0; histN = 0; settledRun = noFingerRun = noDataRun = 0;
  lastTickMs = millis();
  setState(ST_SETTLING);
  Serial.printf("[%lu] settling\n", (unsigned long)(millis() / 1000));
}

void startRecording(uint16_t extraFlags) {
  recSettleS = (uint16_t)((millis() - phaseStartMs) / 1000);
  recExtraFlags = extraFlags;
  sensor.clearFifo();
  sensor.clearOverflow();
  recDiscard = 100;                                  // 0.25 s after the freeze
  recFrames = 0;
  recTarget = ((uint32_t)cfg.read_s + 1) * NOMINAL_FS;   // +1 s margin
  if (recTarget / dsp::DECIM > outCap) recTarget = outCap * dsp::DECIM;
  decRed.begin(yRed, outCap);
  decIr.begin(yIr, outCap);
  stRed = dsp::RawStats();
  stIr = dsp::RawStats();
  gotFirst = false;
  recStartMs = millis();
  recStartUnix = nowUnix();
  setState(ST_RECORDING);
  Serial.printf("[%lu] recording %u s (settled after %u s)\n",
                (unsigned long)(millis() / 1000), cfg.read_s, recSettleS);
}

// One second of settling: LED current control and the flat-baseline test.
void settleTick() {
  uint32_t elapsed = (millis() - phaseStartMs) / 1000;
  if (accN == 0) {                                   // no samples at all: wiring
    if (++noDataRun >= 3) { noDataRun = 0; sensor.configure(); }
    if (elapsed >= cfg.settle_max_s) abortCycle(RSN_NO_SENSOR);
    return;
  }
  float dcRed = (float)(accRed / accN), dcIr = (float)(accIr / accN);
  accRed = accIr = 0; accN = 0;
  lastDcIr = dcIr;
  if (sensor.agc(dcRed, dcIr)) {                     // current stepped: restart the clock
    histN = 0; settledRun = 0;
  } else {
    if (histN == 10) { memmove(histT, histT + 1, 9 * sizeof(float)); memmove(histDc, histDc + 1, 9 * sizeof(float)); histN = 9; }
    histT[histN] = (float)elapsed; histDc[histN] = dcIr; histN++;
  }
  float drift = NAN;
  if (histN >= 6) {                                  // least-squares slope, counts/s
    float mt = 0, md = 0;
    for (int i = 0; i < histN; i++) { mt += histT[i]; md += histDc[i]; }
    mt /= histN; md /= histN;
    float num = 0, den = 0;
    for (int i = 0; i < histN; i++) { num += (histT[i] - mt) * (histDc[i] - md); den += (histT[i] - mt) * (histT[i] - mt); }
    if (den > 0) drift = num / den;
  }
  bool inBand = dcIr >= 35000.0f && dcIr <= 210000.0f && dcRed < 250000.0f;
  bool flat = !isnan(drift) && fabsf(drift) <= 25.0f;
  settledRun = (inBand && flat) ? settledRun + 1 : 0;
  noFingerRun = dcIr < dsp::NO_FINGER_DC ? noFingerRun + 1 : 0;

  if (elapsed >= 6 && noFingerRun >= 4) { abortCycle(RSN_NO_FINGER); return; }
  if (elapsed >= cfg.settle_min_s && settledRun >= 3) { startRecording(0); return; }
  if (elapsed >= cfg.settle_max_s) {
    if (inBand) startRecording(F_NOT_SETTLED);       // record; the phone decides
    else abortCycle((dcIr > 210000.0f || dcRed >= 250000.0f) ? RSN_SATURATED : RSN_TOO_DARK);
  }
}

void finishRecording() {
  sensor.shutdown();
  setState(ST_PROCESSING);
  uint32_t t0 = millis();
  float fsRaw = NOMINAL_FS;
  if (gotFirst && framesAtLast > framesAtFirst && tLastUs != tFirstUs) {
    fsRaw = (float)((double)(framesAtLast - framesAtFirst) * 1e6 / (double)(uint32_t)(tLastUs - tFirstUs));
    if (fsRaw < 300 || fsRaw > 500) fsRaw = NOMINAL_FS;
  }
  size_t n = decIr.finish();
  decRed.finish();
  dsp::Checks c = dsp::quickChecks(yIr, n, fsRaw / dsp::DECIM, (float)stIr.mean(), scratch);

  dsp::ReadingInfo ri;
  ri.id = nextReadingId();
  ri.t_start = recStartUnix;
  ri.uptime_s = recStartMs / 1000;
  ri.fs_raw = fsRaw;
  ri.settle_s = recSettleS;
  ri.batt_mv = batteryMv();
  ri.fifo_ovf = (uint16_t)min<uint32_t>(sensor.overflowEvents, 65535);
  ri.extra_flags = recExtraFlags | (sensor.overflowEvents ? F_FIFO_LOST : 0);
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
  scheduleNext();
  setState(paused ? ST_PAUSED : ST_IDLE);
}

void pumpSensor() {
  static uint32_t rb[32], ib[32];
  int n = sensor.readFifo(rb, ib, 32);
  if (n <= 0) return;
  uint32_t t = micros();
  if (state == ST_SETTLING) {
    for (int i = 0; i < n; i++) { accRed += rb[i]; accIr += ib[i]; }
    accN += n;
    return;
  }
  if (state != ST_RECORDING) return;
  for (int i = 0; i < n; i++) {
    if (recDiscard) { recDiscard--; continue; }
    if (recFrames >= recTarget) break;
    decRed.push(rb[i]); decIr.push(ib[i]);
    stRed.push(rb[i]); stIr.push(ib[i]);
    recFrames++;
  }
  if (recFrames > 0) {                       // sample clock, from read times
    if (!gotFirst) { gotFirst = true; tFirstUs = t; framesAtFirst = recFrames; }
    else { tLastUs = t; framesAtLast = recFrames; }
  }
  if (recFrames >= recTarget) finishRecording();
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
    case ST_SETTLING: return phaseSeconds() < cfg.settle_min_s ? cfg.settle_min_s - phaseSeconds() : 0;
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
    case CMD_SET_SCHEDULE:
      if (m.len >= 6) {
        cfg.sleep_s = constrain(get16(m.b + 1), 10, 3600);
        cfg.settle_min_s = constrain(m.b[3], 0, 120);
        cfg.settle_max_s = constrain(m.b[4], cfg.settle_min_s + 5, 180);
        cfg.read_s = constrain(m.b[5], 30, readMaxS);
        saveConfig(); updateInfo();
        if (state == ST_IDLE) scheduleNext();
        Serial.printf("schedule: sleep %u s, settle %u-%u s, read %u s\n",
                      cfg.sleep_s, cfg.settle_min_s, cfg.settle_max_s, cfg.read_s);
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
      if (state == ST_SETTLING || state == ST_RECORDING) sensor.shutdown();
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
  static const char* names[] = {"idle", "settling", "recording", "processing", "paused", "no sensor"};
  Serial.printf("state %s | next %u s | queue %d (dropped %lu) | BLE %s | time %s | "
                "LED red 0x%02X ir 0x%02X | DC ir %.0f\n",
                names[state], secondsToNext(), qLen, (unsigned long)droppedReadings,
                blelink::connected() ? "connected" : "advertising", timeSynced ? "synced" : "not set",
                sensor.paRed, sensor.paIr, lastDcIr);
}

void handleSerial() {
  if (!Serial.available()) return;
  switch (Serial.read()) {
    case 'm': measureNow = true; Serial.println("# measuring now"); break;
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
  delay(500);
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
  Serial.printf("PSRAM %s, queue %d readings, schedule: sleep %u s, settle %u-%u s, read %u s\n",
                havePsram ? "yes" : "no", qMax, cfg.sleep_s, cfg.settle_min_s,
                cfg.settle_max_s, cfg.read_s);

  if (sensor.begin()) {
    Serial.printf("MAX30102 found (SDA GPIO%u, SCL GPIO%u, part 0x%02X)\n",
                  sensor.sda, sensor.scl, sensor.partId());
    sensor.shutdown();
  } else {
    Serial.println("!! MAX30102 not found -- check VIN->3V3, GND, D9/D10");
  }

  setupBle();
  Serial.printf("Bluetooth: advertising as %s\n", deviceName().c_str());
  nextStartMs = millis() + 5000;                  // first reading 5 s after power-up
  setState(sensor.present ? ST_IDLE : ST_NO_SENSOR);
  updateStatus(false);
}

void loop() {
  uint32_t now = millis();

  // Bluetooth events (flags set by callbacks in the BLE task)
  if (blelink::takeConnectEvent()) {
    Serial.println("# phone connected");
    identifyUntil = now + 400;
  }
  if (blelink::takeDisconnectEvent()) {
    tx.active = tx.waitAck = false;
    for (int i = 0; i < qLen; i++) queue_[i].sends = 0;
    Serial.println("# phone disconnected -- advertising");
    blelink::restartAdvertising();
  }
  CmdMsg m;
  while (xQueueReceive(cmdQueue, &m, 0) == pdTRUE) handleCmd(m);
  handleSerial();

  // measurement
  switch (state) {
    case ST_IDLE:
      if (measureNow || (int32_t)(now - nextStartMs) >= 0) startSettling();
      break;
    case ST_PAUSED:
      if (measureNow) startSettling();
      break;
    case ST_NO_SENSOR: {
      static uint32_t lastTry = 0;
      if (now - lastTry > 5000) {
        lastTry = now;
        if (sensor.begin()) { sensor.shutdown(); setState(paused ? ST_PAUSED : ST_IDLE); scheduleNext(); }
      }
      break;
    }
    case ST_SETTLING:
      pumpSensor();
      if (now - lastTickMs >= 1000) { lastTickMs += 1000; settleTick(); }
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
