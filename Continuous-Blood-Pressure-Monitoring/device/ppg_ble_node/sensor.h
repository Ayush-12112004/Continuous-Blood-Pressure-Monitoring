/* ============================================================================
 * sensor.h -- MAX30102 on the XIAO ESP32-S3, register level (no library).
 *
 * Signal settings are IDENTICAL to ppg_dual_v2.ino, which recorded every
 * capture the model has been calibrated on so far -- change them and those
 * calibration readings stop matching:
 *     multi-LED mode, slot 1 = LED1 (red 660 nm), slot 2 = LED2 (IR 880 nm)
 *     SPO2_CONFIG 0x4F: ADC range 8192 nA, 400 samples/s, 411 us (18-bit)
 *     no sample averaging (it would smear timing)
 *     per-channel LED current control, target DC 90 000 counts
 *     I2C on D9/D10 at 100 kHz, either way round (probed at start)
 *
 * FIFO READING (rev6). The FIFO holds 32 samples = 80 ms. Three things made
 * earlier revisions report "samples lost":
 *   - A full FIFO has write pointer == read pointer, which reads as EMPTY.
 *     With roll-over on (FIFO_CONFIG 0x1F) the chip then kept overwriting
 *     its oldest samples while the code read nothing, so one short delay
 *     became a long run of lost and scrambled samples.
 *   - Clearing the FIFO by writing the pointers one by one can make it look
 *     full for a moment at the start of a recording.
 *   - A failed I2C transfer could take 50 ms (the Wire default timeout) and
 *     could pop samples from the chip that never arrived.
 * Now: roll-over OFF (0x0F -- only what happens when the FIFO is full
 * changes, the signal does not), a full FIFO is recognised from the
 * overflow counter and read whole, every lost sample is COUNTED and its
 * POSITION is known (the FIFO keeps the oldest 32; the lost ones follow
 * them), the read pointer is checked on every poll so samples popped by a
 * failed transfer are counted too, transfers time out after 20 ms, and the
 * FIFO is flushed by moving the read pointer to the write pointer.
 * The sampler (ppg_ble_node.ino) fills a short, counted gap by straight-line
 * interpolation so the timing stays exact, and reports everything.
 * ==========================================================================*/
#pragma once
#include <Arduino.h>
#include <Wire.h>

namespace max3010x {

static const uint8_t ADDR = 0x57;
static const uint8_t PIN_A = 8;      // D9
static const uint8_t PIN_B = 9;      // D10
static const uint32_t I2C_HZ = 100000UL;

enum Reg : uint8_t {
  INTR_STATUS_1 = 0x00, INTR_STATUS_2 = 0x01, INTR_ENABLE_1 = 0x02, INTR_ENABLE_2 = 0x03,
  FIFO_WR_PTR = 0x04, OVF_COUNTER = 0x05, FIFO_RD_PTR = 0x06, FIFO_DATA = 0x07,
  FIFO_CONFIG = 0x08, MODE_CONFIG = 0x09, SPO2_CONFIG = 0x0A,
  LED1_PA = 0x0C, LED2_PA = 0x0D, MULTI_LED_1 = 0x11, MULTI_LED_2 = 0x12,
  PART_ID = 0xFF,
};
static const uint8_t PART_ID_MAX30102 = 0x15;
static const uint8_t SPO2_CFG = 0x4F;       // 8192 nA, 400 Hz, 411 us
static const uint8_t FIFO_CFG = 0x0F;       // no averaging, roll-over OFF, almost-full 15
static const int FRAME_BYTES = 6;
static const int MAX_FRAMES_PER_READ = 16;  // 96 bytes: inside the 128-byte Wire buffer
static const uint16_t I2C_TIMEOUT_MS = 20;  // longest legitimate transfer (16 frames) is ~9 ms
static const uint8_t OVF_TRUSTED_MAX = 14;  // the overflow counter saturates (0x0F on some parts): above this the count is not exact

// What one FIFO poll found. Lost samples are reported with their position:
// lostBefore are missing just BEFORE the frames read now (popped by an
// earlier failed transfer); gapLen are missing after the first gapIndex
// frames of this read (a full FIFO keeps its oldest 32 samples and drops the
// newer ones). unknownLoss: a loss whose size or place is not known.
static const int MAX_GAPS = 4;
struct FifoRead {
  int frames = 0;
  int lostBefore = 0;          // -1: missing before, number unknown
  int ngap = 0;                // overflow gaps inside this read, in order:
  int gapIndex[MAX_GAPS];      //   gapLen[j] samples missing before frame gapIndex[j]
  int gapLen[MAX_GAPS];        //   (-1: number unknown; the place is known)
  bool unknownLoss = false;    // before these frames, place and number unknown
  bool error = false;
  uint32_t busUs = 0;          // time spent on the bus in this poll
};

class Sensor {
 public:
  uint8_t sda = PIN_A, scl = PIN_B;
  uint8_t paRed = 0x7F, paIr = 0x3F;        // LED currents, 0.2 mA per count
  bool present = false;
  volatile uint32_t i2cErrors = 0;          // failed transfers (sampler task)

  bool begin() {
    present = detect() && configure();
    return present;
  }

  // Probe both pin orders; the wires can go either way round.
  bool detect() {
    for (int attempt = 0; attempt < 2; attempt++) {
      uint8_t a = attempt ? PIN_B : PIN_A, b = attempt ? PIN_A : PIN_B;
      Wire.end();
      Wire.begin(a, b, I2C_HZ);
      Wire.setTimeOut(I2C_TIMEOUT_MS);
      delay(30);
      Wire.beginTransmission(ADDR);
      if (Wire.endTransmission() == 0) { sda = a; scl = b; return true; }
    }
    return false;
  }

  bool configure() {
    if (!write(MODE_CONFIG, 0x40)) return false;          // reset
    uint32_t t0 = millis();
    while ((read8(MODE_CONFIG) & 0x40) && millis() - t0 < 200) delay(1);
    uint8_t part = read8(PART_ID);
    if (part == 0x00 || part == 0xFF) return false;
    read8(INTR_STATUS_1); read8(INTR_STATUS_2);
    write(FIFO_CONFIG, FIFO_CFG);
    write(SPO2_CONFIG, SPO2_CFG);
    write(LED1_PA, paRed);
    write(LED2_PA, paIr);
    write(MULTI_LED_1, 0x21);       // slot1 = LED1 (red), slot2 = LED2 (IR)
    write(MULTI_LED_2, 0x00);
    write(MODE_CONFIG, 0x07);       // multi-LED mode, running
    clearFifo();
    write(INTR_ENABLE_1, 0x00);     // polled
    write(INTR_ENABLE_2, 0x00);
    return true;
  }

  uint8_t partId() { return read8(PART_ID); }

  // Sleep: LEDs and ADC off (~1 uA), registers kept.
  void shutdown() { write(MODE_CONFIG, 0x80 | 0x07); }
  // Wake with the LED currents the last reading ended on (the finger has not
  // moved, so the current control starts close to where it settled).
  bool wake() {
    if (!configure()) return false;   // full re-config: robust against brown-outs
    return true;
  }

  // Power-on clear (registers are already 0 after a reset).
  void clearFifo() {
    write(FIFO_WR_PTR, 0); write(OVF_COUNTER, 0); write(FIFO_RD_PTR, 0);
    rdExpected = 0; rdKnown = true; nGap = 0;
  }

  // Drop everything unread WITHOUT the FIFO ever looking full: move the read
  // pointer to the write pointer. A sample arriving in between is just one
  // sample to read next time.
  bool flushFifo() {
    uint8_t wr;
    if (!read(FIFO_WR_PTR, &wr, 1)) { rdKnown = false; return false; }
    wr &= 0x1F;
    bool ok = write(FIFO_RD_PTR, wr) && write(OVF_COUNTER, 0);
    rdExpected = wr; rdKnown = ok; nGap = 0;
    return ok;
  }

  // One poll: up to 32 frames (a full FIFO is read whole).
  FifoRead readFifo(uint32_t* red, uint32_t* ir) {
    FifoRead r;
    uint32_t t0 = micros();
    uint8_t p[3];
    if (!read(FIFO_WR_PTR, p, 3)) { fail(r); r.busUs = micros() - t0; return r; }
    uint8_t wr = p[0] & 0x1F, ovf = p[1] & 0x1F, rd = p[2] & 0x1F;
    if (rdKnown && rd != rdExpected) {          // popped by a failed transfer, never received
      int m = (rd - rdExpected) & 0x1F;
      for (int g = 0; g < nGap;) {
        if (gq[g].after <= m) {                  // an overflow gap among them: all one hole
          m = (m < 0 || gq[g].len < 0) ? -1 : m + gq[g].len;
          for (int h = g + 1; h < nGap; h++) gq[h - 1] = gq[h];
          nGap--;
        } else {
          gq[g].after -= m < 0 ? 0 : m;
          g++;
        }
      }
      r.lostBefore = m;
    }
    int avail = (wr - rd) & 0x1F;
    if (ovf) {                                  // overflow happens only when the FIFO is full
      if (avail == 0) avail = 32;
      // The chip is dropping one sample per period and the counter resets
      // when the first frame is read. A sample dropped between reading the
      // counter and that first read would go uncounted, so wait for the
      // counter to step, then read at once (well inside one 2.5 ms period).
      // The value used must come from a successful read made just before:
      // the counter keeps rising while a failed transfer times out.
      uint32_t ts = micros();
      bool fresh = true;                        // the pointer read just made
      while (ovf <= OVF_TRUSTED_MAX) {
        uint32_t el = micros() - ts;
        if (el >= 4000 && fresh) break;         // no step within a period: chip not sampling?
        if (el >= 60000) { fresh = false; break; }   // the bus keeps failing
        uint8_t v;
        if (!read(OVF_COUNTER, &v, 1)) { fail(r); fresh = false; continue; }
        v &= 0x1F;
        bool stepped = v != ovf;
        ovf = v; fresh = true;
        if (stepped) break;
      }
      // Missing after the 32 stored samples. If a gap is already waiting there,
      // nothing was read since: the same overflow, and the counter (reset only
      // by a read) has kept counting -- update it.
      int len = (!fresh || ovf > OVF_TRUSTED_MAX) ? -1 : ovf;   // -1: stale or saturated count
      if (nGap && gq[nGap - 1].after == 32) gq[nGap - 1].len = len;
      else if (nGap < MAX_GAPS) gq[nGap++] = {32, len};
      else r.unknownLoss = true;
    }
    rdExpected = rd; rdKnown = true;
    static uint8_t buf[MAX_FRAMES_PER_READ * FRAME_BYTES];
    while (r.frames < avail) {
      int chunk = min(avail - r.frames, MAX_FRAMES_PER_READ);
      if (!read(FIFO_DATA, buf, chunk * FRAME_BYTES)) { fail(r); break; }  // next poll counts what it popped
      for (int i = 0; i < chunk; i++) {
        const uint8_t* f = buf + i * FRAME_BYTES;
        red[r.frames + i] = (((uint32_t)f[0] << 16) | ((uint32_t)f[1] << 8) | f[2]) & 0x0003FFFF;
        ir[r.frames + i]  = (((uint32_t)f[3] << 16) | ((uint32_t)f[4] << 8) | f[5]) & 0x0003FFFF;
      }
      r.frames += chunk;
      rdExpected = (rdExpected + chunk) & 0x1F;
    }
    for (int g = 0; g < nGap;) {               // place overflow gaps that fall in this read
      if (gq[g].after <= r.frames) {
        r.gapIndex[r.ngap] = gq[g].after; r.gapLen[r.ngap] = gq[g].len; r.ngap++;
        for (int h = g + 1; h < nGap; h++) gq[h - 1] = gq[h];
        nGap--;
      } else {
        gq[g].after -= r.frames;
        g++;
      }
    }
    if (!r.error) errRun = 0;
    r.busUs = micros() - t0;
    return r;
  }

  // Per-channel LED current control, the same rule as ppg_dual_v2: if the
  // 1-s mean DC leaves 0.6-1.6x of 90 000 counts, scale the current toward
  // the target; cut hard on saturation. Returns true if a current changed.
  bool agc(float dcRed, float dcIr) {
    bool changed = false;
    changed |= agcOne(dcRed, paRed, LED1_PA);
    changed |= agcOne(dcIr, paIr, LED2_PA);
    return changed;
  }
  bool irAtMax() const { return paIr >= PA_MAX; }
  bool irAtMin() const { return paIr <= PA_MIN; }

 private:
  static constexpr float TARGET = 90000.0f;
  static const uint8_t PA_MIN = 4, PA_MAX = 220;

  bool agcOne(float dc, uint8_t& pa, uint8_t reg) {
    if (dc <= 0) return false;
    float p = (float)pa;
    if (dc >= 250000.0f) p *= 0.55f;
    else if (dc < TARGET * 0.6f || dc > TARGET * 1.6f) p *= TARGET / dc;
    else return false;
    if (p < PA_MIN) p = PA_MIN;
    if (p > PA_MAX) p = PA_MAX;
    uint8_t next = (uint8_t)(p + 0.5f);
    if (next == pa) return false;
    pa = next;
    write(reg, pa);
    return true;
  }

  bool write(uint8_t reg, uint8_t v) {
    Wire.beginTransmission(ADDR);
    Wire.write(reg); Wire.write(v);
    return Wire.endTransmission() == 0;
  }
  bool read(uint8_t reg, uint8_t* buf, size_t n) {
    Wire.beginTransmission(ADDR);
    Wire.write(reg);
    if (Wire.endTransmission(false) != 0) return false;
    if (Wire.requestFrom((uint8_t)ADDR, (uint8_t)n) != n) return false;
    for (size_t i = 0; i < n; i++) buf[i] = Wire.read();
    return true;
  }
  uint8_t read8(uint8_t reg) { uint8_t v = 0; read(reg, &v, 1); return v; }

  uint8_t rdExpected = 0;      // where the read pointer should be after our reads
  bool rdKnown = false;
  struct Gap { int after, len; };   // an overflow gap not yet reached: len samples
  Gap gq[MAX_GAPS];                  // (-1 unknown) missing after `after` more leave the FIFO
  int nGap = 0;
  uint8_t errRun = 0;
  void fail(FifoRead& r) {
    r.error = true;
    i2cErrors = i2cErrors + 1;
    if (++errRun >= 3) {       // a stuck bus: restart the I2C peripheral
      errRun = 0;
      Wire.end();
      Wire.begin(sda, scl, I2C_HZ);
      Wire.setTimeOut(I2C_TIMEOUT_MS);
    }
  }
};

}  // namespace max3010x
