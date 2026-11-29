/* ============================================================================
 * sensor.h -- MAX30102 on the XIAO ESP32-S3, register level (no library).
 *
 * Settings are IDENTICAL to ppg_dual_v2.ino, which recorded every capture
 * the model has been calibrated on so far -- change them and those
 * calibration readings stop matching:
 *     multi-LED mode, slot 1 = LED1 (red 660 nm), slot 2 = LED2 (IR 880 nm)
 *     SPO2_CONFIG 0x4F: ADC range 8192 nA, 400 samples/s, 411 us (18-bit)
 *     FIFO_CONFIG 0x1F: no sample averaging (it would smear timing)
 *     per-channel LED current control, target DC 90 000 counts
 *     I2C on D9/D10 at 100 kHz, either way round (probed at start)
 *
 * New here: shutdown() / wake() for the 2-minute sleep between readings
 * (SHDN bit: the LEDs and the ADC stop, registers are kept), and FIFO
 * overflow reporting, because a lost sample breaks the timing a reading
 * is analysed on.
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
static const uint8_t FIFO_CFG = 0x1F;
static const int FRAME_BYTES = 6;
static const int MAX_FRAMES_PER_READ = 16;  // 96 bytes: inside the 128-byte Wire buffer

class Sensor {
 public:
  uint8_t sda = PIN_A, scl = PIN_B;
  uint8_t paRed = 0x7F, paIr = 0x3F;        // LED currents, 0.2 mA per count
  bool present = false;
  volatile uint32_t overflowEvents = 0;     // written by the sampler task              // FIFO overflows since last clearOverflow()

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

  void clearFifo() {
    write(FIFO_WR_PTR, 0); write(OVF_COUNTER, 0); write(FIFO_RD_PTR, 0);
  }
  void clearOverflow() { overflowEvents = 0; }

  // Reads up to maxFrames frames; returns frames read (-1 on I2C error).
  int readFifo(uint32_t* red, uint32_t* ir, int maxFrames) {
    uint8_t p[3];
    if (!read(FIFO_WR_PTR, p, 3)) return -1;
    uint8_t wr = p[0] & 0x1F, ovf = p[1], rd = p[2] & 0x1F;
    if (ovf) { overflowEvents = overflowEvents + 1; write(OVF_COUNTER, 0); }
    int avail = (int)wr - (int)rd;
    if (avail < 0) avail += 32;
    if (avail == 0) return 0;
    if (avail > maxFrames) avail = maxFrames;
    static uint8_t buf[MAX_FRAMES_PER_READ * FRAME_BYTES];
    int done = 0;
    while (done < avail) {
      int chunk = min(avail - done, MAX_FRAMES_PER_READ);
      if (!read(FIFO_DATA, buf, chunk * FRAME_BYTES)) return done;
      for (int i = 0; i < chunk; i++) {
        const uint8_t* f = buf + i * FRAME_BYTES;
        red[done + i] = (((uint32_t)f[0] << 16) | ((uint32_t)f[1] << 8) | f[2]) & 0x0003FFFF;
        ir[done + i]  = (((uint32_t)f[3] << 16) | ((uint32_t)f[4] << 8) | f[5]) & 0x0003FFFF;
      }
      done += chunk;
    }
    return done;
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
};

}  // namespace max3010x
