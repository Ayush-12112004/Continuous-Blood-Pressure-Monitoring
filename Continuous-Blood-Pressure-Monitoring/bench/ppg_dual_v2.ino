/* ============================================================================
 * ppg_dual_v2.ino
 *
 * Dual-wavelength MAX30102 for the Seeed XIAO ESP32-S3.
 *
 * Arduino IDE board: "XIAO_ESP32S3"
 * USB CDC On Boot:   Enabled
 * Serial monitor:    115200 baud
 *
 * WIRING -- four wires, same as v1
 *     VIN -> 3V3     GND -> GND     the two signal wires -> D9 and D10
 *     SDA and SCL can go either way round; setup() probes both orders.
 *
 * WHAT CHANGED FROM v1
 *
 *   v1 fired one emitter at a time. This fires BOTH, in consecutive time
 *   slots of the same frame, giving two simultaneous channels from one
 *   package at no cost in sample rate.
 *
 *   The point is not more light. It is that red (660 nm) and infrared
 *   (880 nm) penetrate to different depths. Red samples shallower, so it
 *   sees proportionally more surface artifact -- strap movement, skin
 *   deformation, the mechanical noise that sits 32 dB above the photon
 *   limit on a wrist. Infrared reaches deeper toward the artery.
 *
 *   That makes red a reference channel for the artifact in the infrared
 *   channel. Subtract a scaled red from IR and the common-mode surface
 *   motion cancels while the differential arterial component survives.
 *   No filter can do this, because the artifact and the pulse occupy the
 *   same frequencies -- they are only separable by depth.
 *
 *   Each channel gets its OWN automatic gain control. Red is absorbed far
 *   more strongly by haemoglobin, so it needs considerably more drive than
 *   infrared to return the same count. One shared current would leave one
 *   channel dark and the other near saturation.
 *
 * CSV FORMAT
 *   "red,ir" -- both raw 18-bit counts. v1 emitted "raw,filtered"; these
 *   look alike to a parser, which is why the firmware version string below
 *   is machine-readable and the host tools check it.
 *
 * COMMANDS
 *   d   diagnostics (default)        c   CSV stream at 400 Hz
 *   a   toggle AGC                   +/- nudge both LED currents
 *   i   I2C scan                     h   help
 *
 * NOT A MEDICAL DEVICE. Research prototype only.
 * ==========================================================================*/

#include <Arduino.h>
#include <Wire.h>
#include <math.h>
#include <algorithm>

#define FW_VERSION "v2 rev1 2026-11-28  dual-wavelength red+IR  adc8192"

// ---------------------------------------------------------------- pin map --
#define PIN_I2C_1   8     // D9
#define PIN_I2C_2   9     // D10
#define I2C_HZ      100000UL
#define MAX3010X_ADDR 0x57

// ------------------------------------------------------------- registers ---
#define REG_INTR_STATUS_1  0x00
#define REG_INTR_STATUS_2  0x01
#define REG_INTR_ENABLE_1  0x02
#define REG_INTR_ENABLE_2  0x03
#define REG_FIFO_WR_PTR    0x04
#define REG_OVF_COUNTER    0x05
#define REG_FIFO_RD_PTR    0x06
#define REG_FIFO_DATA      0x07
#define REG_FIFO_CONFIG    0x08
#define REG_MODE_CONFIG    0x09
#define REG_SPO2_CONFIG    0x0A
#define REG_LED1_PA        0x0C   // red  660 nm
#define REG_LED2_PA        0x0D   // IR   880 nm
#define REG_MULTI_LED_1    0x11
#define REG_MULTI_LED_2    0x12
#define REG_PART_ID        0xFF
#define PART_ID_MAX30102   0x15

#define FS          400.0f
#define BUF_N       1200          // 3 s of history per channel
#define FULL_SCALE  262143.0f

// Two active slots means 6 bytes per FIFO frame. A 32-frame FIFO is 192
// bytes, which overruns the 128-byte Wire buffer, so reads are chunked.
#define FRAME_BYTES 6
#define MAX_FRAMES_PER_READ 16    // 96 bytes, comfortably inside the buffer

uint8_t pinSda = PIN_I2C_1, pinScl = PIN_I2C_2;

enum Mode { MODE_DIAG, MODE_CSV };
Mode mode = MODE_DIAG;
bool agcEnabled = true;
bool gotSamples = false;          // declared before Chan: its methods use it
uint8_t noDataSeconds = 0;

// Explicit forward declaration. Chan's methods call this, and relying on the
// IDE's auto-generated prototype landing in the right place is how the file
// breaks on a different core version.
bool regWrite(uint8_t reg, uint8_t v);

// ============================================================================
//  One optical channel
// ============================================================================
// Everything that touches a Chan is a MEMBER function, deliberately. The
// Arduino IDE hoists prototypes for free functions above your struct
// definitions, so a free function taking Chan& fails with "'Chan' was not
// declared in this scope". Member functions are never auto-prototyped.
//
// The constructor is also deliberate: a struct carrying default member
// initialisers is not an aggregate before C++14, and ESP32 core 2.x builds
// at C++11, so brace initialisation would not compile there.
struct Chan {
  const char* name;
  uint8_t  reg;              // LED current register
  uint8_t  pa;               // current, 0.2 mA per count

  Chan(const char* n, uint8_t r, uint8_t p) : name(n), reg(r), pa(p) {}

  float    filtBuf[BUF_N];
  int      head = 0;
  uint32_t count = 0;

  double   dcAccum = 0;
  uint32_t dcCount = 0;
  float    dcMean = 0;

  // one biquad pair per channel; identical coefficients, separate state
  float hb0=0, hb1=0, hb2=0, ha1=0, ha2=0, hz1=0, hz2=0;
  float lb0=0, lb1=0, lb2=0, la1=0, la2=0, lz1=0, lz2=0;

  void setHighpass(float fc, float fs) {
    float w0 = 2.0f*PI*fc/fs, c = cosf(w0);
    float al = sinf(w0)/(2.0f*0.70710678f), a0 = 1+al;
    hb0 = ((1+c)/2)/a0; hb1 = (-(1+c))/a0; hb2 = hb0;
    ha1 = (-2*c)/a0;    ha2 = (1-al)/a0;   hz1 = hz2 = 0;
  }
  void setLowpass(float fc, float fs) {
    float w0 = 2.0f*PI*fc/fs, c = cosf(w0);
    float al = sinf(w0)/(2.0f*0.70710678f), a0 = 1+al;
    lb0 = ((1-c)/2)/a0; lb1 = (1-c)/a0; lb2 = lb0;
    la1 = (-2*c)/a0;    la2 = (1-al)/a0; lz1 = lz2 = 0;
  }
  inline float filter(float x) {
    float y = hb0*x + hz1;
    hz1 = hb1*x - ha1*y + hz2;
    hz2 = hb2*x - ha2*y;
    float z = lb0*y + lz1;
    lz1 = lb1*y - la1*z + lz2;
    lz2 = lb2*y - la2*z;
    return z;
  }

  void push(uint32_t raw) {
    dcAccum += raw; dcCount++; count++;
    filtBuf[head] = filter((float)raw);
    head = (head + 1) % BUF_N;
  }

  float acAmplitude() {
    int n = (int)min((uint32_t)BUF_N, count);
    if (n < 200) return 0;
    static float tmp[BUF_N];
    memcpy(tmp, filtBuf, n * sizeof(float));
    std::sort(tmp, tmp + n);
    return tmp[(int)(n*0.98f)] - tmp[(int)(n*0.02f)];
  }
  float pi() { return dcMean > 0 ? 100.0f * acAmplitude() / dcMean : 0.0f; }
  float lastFiltered() { return filtBuf[(head - 1 + BUF_N) % BUF_N]; }

  void setCurrent(uint8_t newPa) {
    pa = newPa;
    regWrite(reg, newPa);
    Serial.printf("# %s LED -> 0x%02X (~%.1f mA)\n", name, newPa, newPa * 0.2f);
  }

  // Proportional, per channel. Red is absorbed far more strongly by
  // haemoglobin than IR, so it needs noticeably more drive for the same
  // count; one shared current would leave one channel dark and the other
  // near saturation.
  void runAgc() {
    const float target = 90000.0f, pa_min = 4.0f, pa_max = 220.0f;
    if (!agcEnabled || !gotSamples || dcMean <= 0) return;
    float p = (float)pa;
    if (dcMean >= 250000.0f)                                    p *= 0.55f;
    else if (dcMean < target * 0.6f || dcMean > target * 1.6f)  p *= target / dcMean;
    else return;
    if (p < pa_min) p = pa_min;
    if (p > pa_max) p = pa_max;
    uint8_t next = (uint8_t)(p + 0.5f);
    if (next != pa) setCurrent(next);
  }
};

Chan RED("RED", REG_LED1_PA, 0x7F);
Chan IR ("IR ", REG_LED2_PA, 0x3F);

// ------------------------------------------------------------- I2C helpers --
bool regWrite(uint8_t reg, uint8_t v) {
  Wire.beginTransmission(MAX3010X_ADDR);
  Wire.write(reg); Wire.write(v);
  return Wire.endTransmission() == 0;
}
bool regRead(uint8_t reg, uint8_t* buf, size_t n) {
  Wire.beginTransmission(MAX3010X_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint8_t)MAX3010X_ADDR, (uint8_t)n) != n) return false;
  for (size_t i = 0; i < n; i++) buf[i] = Wire.read();
  return true;
}
uint8_t regRead8(uint8_t reg) { uint8_t v = 0; regRead(reg, &v, 1); return v; }

bool autoDetectI2C() {
  for (int attempt = 0; attempt < 2; attempt++) {
    uint8_t sda = attempt ? PIN_I2C_2 : PIN_I2C_1;
    uint8_t scl = attempt ? PIN_I2C_1 : PIN_I2C_2;
    if (attempt) Wire.end();
    Wire.begin(sda, scl, I2C_HZ);
    delay(60);
    Wire.beginTransmission(MAX3010X_ADDR);
    if (Wire.endTransmission() == 0) {
      pinSda = sda; pinScl = scl;
      Serial.printf("sensor found with SDA=GPIO%u (D%d), SCL=GPIO%u (D%d)\n",
                    sda, sda == 8 ? 9 : 10, scl, scl == 8 ? 9 : 10);
      return true;
    }
  }
  return false;
}

void i2cScan() {
  Serial.println(F("\nscanning I2C bus..."));
  int found = 0;
  for (uint8_t a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) {
      Serial.printf("  device at 0x%02X%s\n", a,
                    a == MAX3010X_ADDR ? "   <- MAX3010x" : "");
      found++;
    }
  }
  if (!found) {
    Serial.println(F("  nothing found."));
    Serial.println(F("  check: VIN on 3V3, GND joined, signal wires on D9 and D10"));
    Serial.println(F("  then measure SDA idle voltage -- it must be near 3.3V."));
  }
  Serial.println();
}

// ------------------------------------------------------------ sensor init --
bool configureSensor() {
  if (!regWrite(REG_MODE_CONFIG, 0x40)) return false;
  uint32_t t0 = millis();
  while ((regRead8(REG_MODE_CONFIG) & 0x40) && millis() - t0 < 200) delay(1);

  uint8_t part = regRead8(REG_PART_ID);
  Serial.printf("PART_ID = 0x%02X ", part);
  if (part == PART_ID_MAX30102) Serial.println(F("(MAX30102 / MAX30105 ok)"));
  else { Serial.println(F("<- unexpected")); if (part == 0x00 || part == 0xFF) return false; }

  regRead8(REG_INTR_STATUS_1); regRead8(REG_INTR_STATUS_2);

  regWrite(REG_FIFO_CONFIG, 0x1F);   // SMP_AVE=0 (averaging destroys timing)
  regWrite(REG_SPO2_CONFIG, 0x4F);   // ADC 8192 nA, 400 Hz, 411 us (18-bit)

  regWrite(REG_LED1_PA, RED.pa);
  regWrite(REG_LED2_PA, IR.pa);

  // SLOT1 = bits[2:0] = 0x01 (LED1, red).  SLOT2 = bits[6:4] = 0x02 (LED2, IR).
  // Two slots at 411 us is 822 us of a 2500 us frame -- fits at 400 Hz.
  regWrite(REG_MULTI_LED_1, 0x21);
  regWrite(REG_MULTI_LED_2, 0x00);   // slots 3 and 4 off
  regWrite(REG_MODE_CONFIG, 0x07);   // multi-LED mode

  regWrite(REG_FIFO_WR_PTR, 0x00);
  regWrite(REG_OVF_COUNTER, 0x00);
  regWrite(REG_FIFO_RD_PTR, 0x00);
  regWrite(REG_INTR_ENABLE_1, 0x00); // polled
  regWrite(REG_INTR_ENABLE_2, 0x00);
  return true;
}

// ------------------------------------------------------------- FIFO reader --
// Returns frames read. Each frame is one red sample and one IR sample taken
// in consecutive slots of the same frame -- about 400 us apart, which is far
// tighter than any motion they are meant to share.
int readFifo(uint32_t* red, uint32_t* ir, int maxFrames) {
  uint8_t p[3];
  if (!regRead(REG_FIFO_WR_PTR, p, 3)) return -1;
  uint8_t wr = p[0] & 0x1F, ovf = p[1], rd = p[2] & 0x1F;
  if (ovf) regWrite(REG_OVF_COUNTER, 0x00);

  int avail = (int)wr - (int)rd;
  if (avail < 0) avail += 32;
  if (avail == 0) return 0;
  if (avail > maxFrames) avail = maxFrames;

  static uint8_t buf[MAX_FRAMES_PER_READ * FRAME_BYTES];
  int done = 0;
  while (done < avail) {
    int chunk = min(avail - done, MAX_FRAMES_PER_READ);
    if (!regRead(REG_FIFO_DATA, buf, chunk * FRAME_BYTES)) return done;
    for (int i = 0; i < chunk; i++) {
      const uint8_t* f = buf + i * FRAME_BYTES;
      red[done + i] = (((uint32_t)f[0] << 16) | ((uint32_t)f[1] << 8) | f[2]) & 0x0003FFFF;
      ir [done + i] = (((uint32_t)f[3] << 16) | ((uint32_t)f[4] << 8) | f[5]) & 0x0003FFFF;
    }
    done += chunk;
  }
  return done;
}

// ----------------------------------------------------------------- console --
void printHelp() {
  Serial.println("# fw " FW_VERSION);
  Serial.println(F("\n--- commands ---"));
  Serial.println(F("  d  diagnostics (both channels)"));
  Serial.println(F("  c  CSV stream at 400 Hz   format: red,ir"));
  Serial.println(F("  a  toggle AGC (OFF to capture, ON after moving site)"));
  Serial.println(F("  +  both LEDs up      -  both LEDs down"));
  Serial.println(F("  i  I2C scan          h  help"));
  Serial.println(F("\nexpected perfusion index: fingertip 1-10 %, wrist 0.1-1 %\n"));
}

void handleSerial() {
  if (!Serial.available()) return;
  switch (Serial.read()) {
    case 'd': mode = MODE_DIAG; Serial.println(F("\n# diagnostics")); break;
    case 'c': mode = MODE_CSV;  Serial.println(F("# csv red,ir @400Hz")); break;
    case 'a': agcEnabled = !agcEnabled;
              Serial.printf("# AGC %s\n", agcEnabled ? "ON" : "OFF (LEDs frozen)");
              break;
    case '+': RED.setCurrent((uint8_t)min(255, RED.pa + 8));
              IR.setCurrent((uint8_t)min(255, IR.pa + 8));  break;
    case '-': RED.setCurrent((uint8_t)max(4, RED.pa - 8));
              IR.setCurrent((uint8_t)max(4, IR.pa - 8));    break;
    case 'i': i2cScan(); break;
    case 'h': printHelp(); break;
    default: break;
  }
}

// ------------------------------------------------------------ setup / loop --
void setup() {
  Serial.begin(115200);
  delay(800);
  Serial.println(F("\n\n=== MAX30102 dual-wavelength ==="));
  Serial.println("fw " FW_VERSION);
  Serial.println(F("XIAO ESP32-S3  |  I2C on D9 + D10  |  VIN=3V3  GND=GND\n"));

  if (!autoDetectI2C()) Serial.println(F("!! sensor did not answer on either pin order"));
  i2cScan();

  if (!configureSensor())
    Serial.println(F("\n!! sensor did not configure. Fix wiring, press reset.\n"));
  else
    Serial.println(F("configured: RED slot 1 + IR slot 2, 400 Hz, 411 us, no averaging\n"));

  // Identical coefficients on both channels. Any difference in filter phase
  // response would show up as a fixed offset between them, which is exactly
  // what the cancellation is trying to measure.
  RED.setHighpass(0.5f, FS); RED.setLowpass(8.0f, FS);
  IR.setHighpass(0.5f, FS);  IR.setLowpass(8.0f, FS);

  printHelp();
}

void loop() {
  handleSerial();

  static uint32_t rbuf[32], ibuf[32];
  int n = readFifo(rbuf, ibuf, 32);

  if (n > 0) {
    for (int i = 0; i < n; i++) {
      RED.push(rbuf[i]);
      IR.push(ibuf[i]);
      if (mode == MODE_CSV) Serial.printf("%u,%u\n", rbuf[i], ibuf[i]);
    }
  }

  uint32_t now = millis();
  static uint32_t lastSlow = 0;
  if (now - lastSlow >= 1000) {
    lastSlow = now;
    gotSamples = (RED.dcCount > 0);
    if (gotSamples) {
      RED.dcMean = (float)(RED.dcAccum / RED.dcCount);
      IR.dcMean  = (float)(IR.dcAccum  / IR.dcCount);
      RED.dcAccum = IR.dcAccum = 0;
      RED.dcCount = IR.dcCount = 0;
      noDataSeconds = 0;
    } else {
      RED.dcMean = IR.dcMean = 0;
      if (++noDataSeconds >= 3) {
        noDataSeconds = 0;
        Serial.println(F("# no data -- reconfiguring sensor"));
        if (configureSensor()) Serial.println(F("# sensor responded"));
      }
    }
    RED.runAgc();
    IR.runAgc();

    if (mode == MODE_DIAG) {
      const char* verdict;
      float worst = min(RED.dcMean, IR.dcMean);
      float best  = max(RED.dcMean, IR.dcMean);
      if (!gotSamples)            verdict = "NO DATA FROM SENSOR -- check wiring, press 'i'";
      else if (best > 250000)     verdict = "SATURATED -- press '-'";
      else if (worst < 5000)      verdict = "one channel TOO DARK -- press '+'";
      else if (!agcEnabled)       verdict = "AGC OFF -- press 'a' after moving site";
      else if (IR.pi() < 0.05f)   verdict = "no pulse -- wrong spot?";
      else if (IR.pi() < 0.3f)    verdict = "weak";
      else if (IR.pi() < 1.0f)    verdict = "ok for wrist";
      else                        verdict = "good";

      Serial.printf("RED %7.0f PI %5.2f%% LED 0x%02X | IR %7.0f PI %5.2f%% LED 0x%02X | %s\n",
                    RED.dcMean, RED.pi(), RED.pa,
                    IR.dcMean,  IR.pi(),  IR.pa, verdict);
    }
  }

  delay(2);
}
