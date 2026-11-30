// fifo_sim.cpp -- runs the firmware's real sensor.h (FIFO polling) and
// fifo_gap.h (gap filling) against a simulated MAX30102, with the delays and
// failed I2C transfers that make a real clip lose samples.
//
//   g++ -O2 -std=c++17 -Imock -I../ppg_ble_node fifo_sim.cpp -o fifo_sim && ./fifo_sim
//
// The simulated sensor produces sample k with red = 100000 + k and
// ir = 50000 + k, so the output stream shows directly whether every sample
// is in its right place: consecutive frames must differ by exactly 1 unless
// the second one is flagged FR_BREAK.
#include "Arduino.h"
#include "Wire.h"
#include "sensor.h"
#include "fifo_gap.h"
#include <cstdio>
#include <random>
#include <vector>
#include <cstdlib>

uint64_t g_simUs = 0;
TwoWire Wire;
static std::mt19937_64 rng(12345);
static double urand() { return std::uniform_real_distribution<double>(0, 1)(rng); }

// ---------------------------------------------------------------- the sensor
struct Chip {
  uint32_t periodUs = 2507;          // a real part runs ~0.3 % slow
  uint64_t nextUs = 0;
  bool running = false, rollover = true;
  uint8_t ovfSat = 15;
  uint32_t fr[32], fi[32];
  uint8_t wr = 0, rd = 0, count = 0, ovf = 0;
  uint32_t k = 0;                    // index of the next sample produced
  uint64_t lost = 0;                 // samples the chip could not store
  uint8_t reg = 0;
  int byteInFrame = 0;
  void produce() {
    uint32_t r = 100000 + k % 150000, i = 50000 + k % 150000;   // stays inside 18 bits
    if (count == 32) {
      if (rollover) { fr[wr] = r; fi[wr] = i; wr = (wr + 1) & 31; rd = (rd + 1) & 31; }
      if (ovf < ovfSat) ovf++;
      lost++;
    } else {
      fr[wr] = r; fi[wr] = i; wr = (wr + 1) & 31; count++;
    }
    k++;
  }
  void advanceTo(uint64_t t) { while (running && nextUs <= t) { produce(); nextUs += periodUs; } }
  void writeReg(uint8_t a, uint8_t v) {
    switch (a) {
      case max3010x::FIFO_WR_PTR: wr = v & 31; count = (wr - rd) & 31; break;
      case max3010x::OVF_COUNTER: ovf = v & 31; break;
      case max3010x::FIFO_RD_PTR: rd = v & 31; count = (wr - rd) & 31; break;
      case max3010x::FIFO_CONFIG: rollover = (v >> 4) & 1; break;
      case max3010x::MODE_CONFIG:
        if (v & 0x40) { wr = rd = count = ovf = 0; running = false; }
        else if ((v & 0x80) == 0 && (v & 7)) { if (!running) nextUs = g_simUs + periodUs; running = true; }
        else running = false;
        break;
      default: break;
    }
  }
  // one byte read at the current register
  uint8_t readByte(bool& popped) {
    popped = false;
    switch (reg) {
      case max3010x::FIFO_WR_PTR: reg++; return wr;
      case max3010x::OVF_COUNTER: reg++; return ovf;
      case max3010x::FIFO_RD_PTR: reg++; return rd;
      case max3010x::FIFO_DATA: {
        uint32_t r = fr[rd], i = fi[rd];
        uint8_t b[6] = {uint8_t(r >> 16), uint8_t(r >> 8), uint8_t(r), uint8_t(i >> 16), uint8_t(i >> 8), uint8_t(i)};
        uint8_t out = b[byteInFrame];
        if (++byteInFrame == 6) {
          byteInFrame = 0;
          if (count > 0) { rd = (rd + 1) & 31; count--; ovf = 0; popped = true; }
        }
        return out;
      }
      case max3010x::PART_ID: return 0x15;
      default: return 0;
    }
  }
} chip;

void simAdvance(uint64_t us) { g_simUs += us; chip.advanceTo(g_simUs); }

// I2C at 100 kHz: ~90 us per byte, ~60 us per transfer. Failures: a NACK
// (fast) or a timeout (costs Wire's timeout), at a random byte.
static double pFail = 0.0;
static uint64_t failures = 0;
static uint64_t failCostUs() { return urand() < 0.5 ? 1000 : (uint64_t)Wire.timeoutMs * 1000; }

uint8_t TwoWire::endTransmission(bool) {
  simAdvance(60 + 90 * (1 + txLen));
  if (pFail > 0 && urand() < pFail) { failures++; simAdvance(failCostUs()); return 2; }
  if (txLen >= 1) { chip.reg = tx[0]; chip.byteInFrame = 0; }
  if (txLen == 2) chip.writeReg(tx[0], tx[1]);
  return 0;
}
uint8_t TwoWire::requestFrom(uint8_t, uint8_t n) {
  rxLen = rxPos = 0;
  simAdvance(60 + 90);
  size_t failAt = (pFail > 0 && urand() < pFail) ? (size_t)(urand() * n) : (size_t)-1;
  for (size_t j = 0; j < n; j++) {
    if (j == failAt) { failures++; chip.byteInFrame = 0; simAdvance(failCostUs()); return (uint8_t)rxLen; }
    simAdvance(90);
    bool popped;
    rx[rxLen++] = chip.readByte(popped);
  }
  chip.byteInFrame = 0;
  return (uint8_t)rxLen;
}

// ---------------------------------------------------------------- the run
struct Out { uint32_t r; uint8_t flag; };
struct VecPush {
  std::vector<Out>* v;
  bool operator()(uint32_t r, uint32_t, uint8_t flag) { v->push_back({r, flag}); return true; }
};

struct Result { uint64_t samples, chipLost, filled, breaks, misplaced, failures, polls, overflows; };

static Result run(double stallProb, int stallMinMs, int stallMaxMs, double failProb, double seconds) {
  chip = Chip();
  g_simUs = 0; failures = 0; pFail = 0;
  max3010x::Sensor s;
  if (!s.begin()) { printf("sensor not found\n"); exit(1); }
  simAdvance(10000);
  s.flushFifo();
  pFail = failProb;
  std::vector<Out> out;
  VecPush push{&out};
  fifogap::Filler<VecPush> fill(14);
  uint32_t rb[32], ib[32];
  uint64_t next = g_simUs, polls = 0, overflows = 0;
  uint64_t end = g_simUs + (uint64_t)(seconds * 1e6);
  while (g_simUs < end) {
    next += 5000;
    if (urand() < stallProb) next += (uint64_t)(stallMinMs + urand() * (stallMaxMs - stallMinMs)) * 1000;
    if (g_simUs < next) simAdvance(next - g_simUs);
    else next = g_simUs;                              // vTaskDelayUntil after an overrun
    max3010x::FifoRead f = s.readFifo(rb, ib);
    polls++;
    if (f.ngap) overflows++;
    fill.poll(f, rb, ib, push);                       // exactly what the firmware's sampler task does
  }
  Result res{};
  res.samples = out.size(); res.chipLost = chip.lost; res.failures = failures; res.polls = polls;
  res.overflows = overflows;
  for (size_t j = 0; j < out.size(); j++) {
    if (out[j].flag & fifogap::FR_FILLED) res.filled++;
    if (out[j].flag & fifogap::FR_BREAK) { res.breaks++; continue; }
    if (j > 0 && (out[j].r - 100000) != (out[j - 1].r - 100000 + 1) % 150000) {
      res.misplaced++;                                // timing wrong and NOT flagged
      if (getenv("SIM_DEBUG") && res.misplaced <= 3)
        printf("  misplaced at frame %zu: %u after %u (flags %u, %u)\n", j, out[j].r - 100000,
               out[j - 1].r - 100000, out[j].flag, out[j - 1].flag);
    }
  }
  return res;
}

int main() {
  struct Case { const char* name; double stallP; int lo, hi; double failP; };
  Case cases[] = {
    {"no delays, no I2C errors", 0, 0, 0, 0},
    {"I2C errors 0.5% (NACK or 20 ms timeout)", 0, 0, 0, 0.005},
    {"I2C errors 2%", 0, 0, 0, 0.02},
    {"delays 60-79 ms in 1% of polls", 0.01, 60, 79, 0},
    {"delays 80-110 ms in 0.5% of polls (FIFO overflows)", 0.005, 80, 110, 0},
    {"delays 80-110 ms + I2C errors 1%", 0.005, 80, 110, 0.01},
    {"delays 150-300 ms (too long to fill)", 0.002, 150, 300, 0},
  };
  printf("%-52s %8s %8s %8s %8s %8s %10s\n", "case (600 s each)", "samples", "lost", "filled", "breaks",
         "I2C err", "misplaced");
  int bad = 0;
  for (auto& c : cases) {
    Result r = run(c.stallP, c.lo, c.hi, c.failP, 600);
    printf("%-52s %8llu %8llu %8llu %8llu %8llu %10llu\n", c.name, (unsigned long long)r.samples,
           (unsigned long long)r.chipLost, (unsigned long long)r.filled, (unsigned long long)r.breaks,
           (unsigned long long)r.failures, (unsigned long long)r.misplaced);
    // every misplacement must be an off-by-one right after an overflow
    if (getenv("SIM_DEBUG")) printf("  overflow polls %llu\n", (unsigned long long)r.overflows);
    if (r.misplaced) bad++;
  }
  printf(bad ? "FAIL\n" : "ok: every kept sample is in its right place (or flagged as a break)\n");
  return bad;
}
