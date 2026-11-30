/* ============================================================================
 * fifo_gap.h -- turns what the sensor FIFO polls deliver into an unbroken
 * 400 Hz sample stream (rev6).
 *
 * Portable C++ (no Arduino headers): test/fifo_sim.cpp runs this exact code
 * against a simulated MAX30102 with delays and failed I2C transfers.
 *
 * sensor.h reports every lost sample with its position: lostBefore (popped
 * by a failed transfer, missing just before the frames now read) and
 * lostAfter (dropped by a full FIFO, missing just after them). A gap of
 * known size, up to maxFill samples, is filled by straight-line
 * interpolation between the samples on either side, so every later sample
 * keeps its correct time. Anything else -- a loss of unknown size, a gap
 * longer than maxFill, a frame the ring buffer had no room for -- puts
 * FR_BREAK on the next frame: the timing is broken there.
 *
 * After a FIFO overflow the count can be one short (a sample lost between
 * reading the counter and emptying the FIFO is not counted by the chip), so
 * filled gaps are exact to within one sample (2.5 ms).
 * ==========================================================================*/
#pragma once
#include <stdint.h>
#include <math.h>

namespace fifogap {

enum : uint8_t { FR_FILLED = 1, FR_BREAK = 2 };

// push(r, i, flag) -> false if the frame could not be stored (ring full)
template <class Push>
class Filler {
 public:
  explicit Filler(int maxFill) : maxFill_(maxFill) {}

  void reset() { pending_ = 0; broken_ = false; haveLast_ = false; }
  void lost(int n) { if (n > 0) pending_ += n; else if (n < 0) broken_ = true; }   // n < 0: unknown
  void unknownLoss() { broken_ = true; }

  // Everything one sensor poll delivered (sensor.h FifoRead), in order.
  template <class Read>
  void poll(const Read& f, const uint32_t* red, const uint32_t* ir, Push& push) {
    if (f.unknownLoss) unknownLoss();
    lost(f.lostBefore);                     // popped by a failed transfer: just before these
    int g = 0;
    for (int k = 0; k < f.frames; k++) {
      while (g < f.ngap && f.gapIndex[g] == k) lost(f.gapLen[g++]);   // dropped by a full FIFO
      frame(red[k], ir[k], push);
    }
    while (g < f.ngap) lost(f.gapLen[g++]);  // after the last frame: before the next poll's
  }

  void frame(uint32_t r, uint32_t i, Push& push) {
    bool brk = broken_;
    broken_ = false;
    if (!brk && pending_ > 0) {
      if (!haveLast_ || pending_ > maxFill_) {
        brk = true;                                      // too long, or nothing to start from
      } else {
        for (int k = 1; k <= pending_; k++) {
          float f = (float)k / (float)(pending_ + 1);
          uint32_t fr = (uint32_t)lroundf((float)lastR_ + f * ((float)r - (float)lastR_));
          uint32_t fi = (uint32_t)lroundf((float)lastI_ + f * ((float)i - (float)lastI_));
          if (!push(fr, fi, FR_FILLED)) { brk = true; break; }
        }
      }
    }
    pending_ = 0;
    if (!push(r, i, brk ? FR_BREAK : 0)) broken_ = true; // no room: the next frame carries the break
    lastR_ = r; lastI_ = i; haveLast_ = true;
  }

 private:
  int maxFill_;
  int pending_ = 0;
  bool broken_ = false, haveLast_ = false;
  uint32_t lastR_ = 0, lastI_ = 0;
};

}  // namespace fifogap
