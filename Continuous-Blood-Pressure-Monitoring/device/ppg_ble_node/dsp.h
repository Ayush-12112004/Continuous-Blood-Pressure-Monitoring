/* ============================================================================
 * dsp.h -- everything the clip does to a reading before it leaves the board.
 *
 * Portable C++ with no Arduino headers: the identical file is compiled on a
 * PC by test/host_test.cpp and run on real captures, so what is verified is
 * what runs on the ESP32.
 *
 * WHAT IT DOES, AND WHY NOT MORE
 *
 *   1. Decimates 400 Hz -> 100 Hz with EXACTLY the filter scipy's
 *      resample_poly(x, 1, 4, padtype="line") uses (81-tap Kaiser(5) FIR,
 *      cut-off at a quarter of the input rate, signal extended at both ends
 *      along the line through its first and last samples). The training data
 *      were stored at 100 Hz, so this is the first step of the shared signal
 *      path, done on the board: 4x less to send, nothing changed.
 *   2. Quantises each channel to int16 with a per-reading scale and offset --
 *      the same packing the VitalDB training windows used.
 *   3. Computes a quick quality pre-check (finger present, clipping, drift,
 *      pulse strength, rhythm, motion) so the phone can tell the wearer what
 *      to fix within a second.
 *
 *   Feature extraction and the model stay on the phone, in the same Python
 *   code the model was trained with. A second implementation of the feature
 *   code in C would be a second signal path, and it would drift.
 * ==========================================================================*/
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <algorithm>
#include "protocol.h"

namespace dsp {

static const int   DECIM = 4;
static const int   HALF = 40;             // 10 * DECIM, as in scipy
static const int   NTAPS = 2 * HALF + 1;  // 81
static const float FULL_SCALE = 262143.0f;

// scipy.signal.firwin(81, 0.25, window=("kaiser", 5.0)) -- sums to 1.
static const float FIR[NTAPS] = {
  -3.5799115519692397e-19f, -0.0002826493947961155f, -0.00052579196542946907f, -0.00047541698372319285f,
  9.2726027350597422e-19f, 0.00073162852724047199f, 0.0012546327308679554f, 0.0010630797667137766f,
  -1.7472805760904004e-18f, -0.0014830129609459291f, -0.0024477084927997236f, -0.0020065313653163737f,
  2.8035592572493556e-18f, 0.002651272519201363f, 0.0042787887572440291f, 0.0034384897676579384f,
  -4.0459880955907583e-18f, -0.0043947913127893616f, -0.0069958192527395293f, -0.0055549713919249401f,
  5.3912076618757558e-18f, 0.0069667290898802201f, 0.011012871024959067f, 0.0086988136875902813f,
  -6.7306397836470481e-18f, -0.010855771610528713f, -0.017172133746420345f, -0.01360637276719563f,
  7.9432457364957966e-18f, 0.017243084699543745f, 0.027647432518231367f, 0.022320837133011542f,
  -8.9111641394119549e-18f, -0.030033587538636729f, -0.050471105705763838f, -0.043494435742885133f,
  9.5357833560552989e-18f, 0.074135704901093794f, 0.15836902171996836f, 0.22490814275255214f,
  0.25015914127227801f, 0.22490814275255214f, 0.15836902171996836f, 0.074135704901093794f,
  9.5357833560552989e-18f, -0.043494435742885133f, -0.050471105705763838f, -0.030033587538636729f,
  -8.9111641394119549e-18f, 0.022320837133011542f, 0.027647432518231367f, 0.017243084699543745f,
  7.9432457364957966e-18f, -0.01360637276719563f, -0.017172133746420345f, -0.010855771610528713f,
  -6.7306397836470481e-18f, 0.0086988136875902813f, 0.011012871024959067f, 0.0069667290898802201f,
  5.3912076618757558e-18f, -0.0055549713919249401f, -0.0069958192527395293f, -0.0043947913127893616f,
  -4.0459880955907583e-18f, 0.0034384897676579384f, 0.0042787887572440291f, 0.002651272519201363f,
  2.8035592572493556e-18f, -0.0020065313653163737f, -0.0024477084927997236f, -0.0014830129609459291f,
  -1.7472805760904004e-18f, 0.0010630797667137766f, 0.0012546327308679554f, 0.00073162852724047199f,
  9.2726027350597422e-19f, -0.00047541698372319285f, -0.00052579196542946907f, -0.0002826493947961155f,
  -3.5799115519692397e-19f,
};

// ----------------------------------------------------------------------------
// Streaming decimate-by-4, identical to resample_poly(x, 1, 4, padtype="line")
// on the whole recording, without storing the 400 Hz samples.
//
// Output m is centred on input 4m and needs inputs 4m-40 .. 4m+40. Interior
// outputs are computed as soon as their last input arrives. The first ten
// need inputs before the start and the last few need inputs after the end;
// scipy extends the signal along the line through the first and last
// samples, which is only known at the end, so those are filled in finish().
//
// Values are kept relative to the first sample: 18-bit counts near 1e5 would
// lose precision in float arithmetic; differences of a few thousand do not.
// ----------------------------------------------------------------------------
class Decim4 {
 public:
  static const int KEEP = 96;   // > NTAPS, and enough head for outputs 0..10

  void begin(float* out, size_t cap) {
    out_ = out; cap_ = cap; n_ = 0; x0_ = 0; last_ = 0; nlive_ = 0;
  }
  void push(uint32_t x) {
    if (n_ == 0) x0_ = (int32_t)x;
    float v = (float)((int32_t)x - x0_);
    if (n_ < (size_t)KEEP) head_[n_] = v;
    ring_[n_ % KEEP] = v;
    last_ = v;
    n_++;
    // input index i = n_-1 completes output m when i == 4m + 40, for m >= 10
    long i = (long)n_ - 1;
    if (i >= 80 && ((i - HALF) % DECIM) == 0) {
      size_t m = (size_t)((i - HALF) / DECIM);
      if (m < cap_) {
        float acc = 0.0f;
        for (int k = 0; k < NTAPS; k++) acc += FIR[k] * ring_[(size_t)(i - k) % KEEP];
        out_[m] = acc;
        nlive_ = m + 1;
      }
    }
  }
  // Completes the edge outputs; returns the number of outputs, ceil(n/4).
  size_t finish() {
    if (n_ < 2) return 0;
    size_t nout = (n_ + DECIM - 1) / DECIM;
    if (nout > cap_) nout = cap_;
    const float slope = last_ / (float)(n_ - 1);    // relative to x0, so x0 -> 0
    for (size_t m = 0; m < nout; m++) {
      long c = (long)(m * DECIM) + HALF;
      bool needs_left = (long)(m * DECIM) - HALF < 0;
      bool needs_right = c > (long)n_ - 1;
      if (!needs_left && !needs_right) continue;   // computed live
      float acc = 0.0f;
      for (int k = 0; k < NTAPS; k++) {
        long i = c - k;
        float v;
        if (i < 0 || i >= (long)n_) v = slope * (float)i;
        else if (i < KEEP) v = head_[i];
        else v = ring_[(size_t)i % KEEP];
        acc += FIR[k] * v;
      }
      out_[m] = acc;
    }
    return nout;
  }
  size_t inputs() const { return n_; }
  int32_t base() const { return x0_; }     // add to every output for absolute counts

 private:
  float* out_ = nullptr;
  size_t cap_ = 0, n_ = 0, nlive_ = 0;
  int32_t x0_ = 0;
  float last_ = 0;
  float head_[KEEP];
  float ring_[KEEP];
};

// ----------------------------------------------------------------------------
// Running statistics of one raw 400 Hz channel: mean, clipping, and the
// least-squares slope ppg_calib computes for its drift check,
//     drift %/min = 100 * slope(counts/s) * 60 / mean
// ----------------------------------------------------------------------------
struct RawStats {
  double n = 0, si = 0, sii = 0, sx = 0, six = 0;
  int32_t x0 = 0;
  uint32_t clipped = 0;
  void push(uint32_t x) {
    if (n == 0) x0 = (int32_t)x;
    double i = n, v = (double)((int32_t)x - x0);
    si += i; sii += i * i; sx += v; six += i * v; n += 1;
    if ((float)x >= FULL_SCALE) clipped++;
  }
  double mean() const { return n > 0 ? x0 + sx / n : 0.0; }
  double slopePerSample() const {
    double den = n * sii - si * si;
    return den != 0 ? (n * six - si * sx) / den : 0.0;
  }
  double driftPctPerMin(double fs) const {
    double m = mean();
    return m > 0 ? 100.0 * slopePerSample() * fs * 60.0 / m : 0.0;
  }
};

// ----------------------------------------------------------------------------
// Quick checks on the 100 Hz infrared channel.
// ----------------------------------------------------------------------------
struct Checks {
  float pi_pct = 0;        // perfusion index: pulse swing / DC
  float hr_bpm = 0;        // from the autocorrelation peak
  float periodicity = 0;   // height of that peak, 0..1 (1 = perfectly regular)
  float artifact_pct = 0;  // share of 1 s stretches with an outlying swing
};

// x: 100 Hz values (any offset), n samples, fs Hz. scratch: 2*n floats.
inline Checks quickChecks(const float* x, size_t n, float fs, float dc, float* scratch) {
  Checks c;
  if (n < 200 || fs <= 0) return c;
  float* hp = scratch;
  float* tmp = scratch + n;
  // high-pass: subtract a centred 1 s moving average (running sums)
  int w = (int)lroundf(fs);
  if (w < 3) w = 3;
  int half = w / 2;
  double run = 0;
  int lo = 0, hi = -1;
  for (size_t i = 0; i < n; i++) {
    int want_lo = (int)i - half < 0 ? 0 : (int)i - half;
    int want_hi = (int)i + half > (int)n - 1 ? (int)n - 1 : (int)i + half;
    while (hi < want_hi) run += x[++hi];
    while (lo < want_lo) run -= x[lo++];
    hp[i] = x[i] - (float)(run / (hi - lo + 1));
  }
  // perfusion index from the 2nd-98th percentile swing
  memcpy(tmp, hp, n * sizeof(float));
  std::sort(tmp, tmp + n);
  float ac = tmp[(size_t)(0.98f * (n - 1))] - tmp[(size_t)(0.02f * (n - 1))];
  c.pi_pct = dc > 0 ? 100.0f * ac / dc : 0.0f;
  // normalised autocorrelation over 35..200 bpm
  double e = 0;
  for (size_t i = 0; i < n; i++) e += (double)hp[i] * hp[i];
  if (e <= 0) return c;
  int lag_min = (int)floorf(fs * 60.0f / 200.0f), lag_max = (int)ceilf(fs * 60.0f / 35.0f);
  if (lag_max >= (int)n / 2) lag_max = (int)n / 2 - 1;
  float best = -1, prev2 = 0, prev1 = 0, r_at[3] = {0, 0, 0};
  int best_lag = 0;
  for (int L = lag_min - 1; L <= lag_max + 1; L++) {
    float s = 0;                      // float: ~0.4 s at 80 MHz instead of ~3 s
    for (size_t i = 0; i + L < n; i++) s += hp[i] * hp[i + L];
    float r = (float)((double)s / e);
    // local maximum at L-1 inside the search range
    if (L - 1 >= lag_min && L - 1 <= lag_max && prev1 > prev2 && prev1 >= r && prev1 > best) {
      best = prev1; best_lag = L - 1; r_at[0] = prev2; r_at[1] = prev1; r_at[2] = r;
    }
    prev2 = prev1; prev1 = r;
  }
  if (best_lag > 0) {
    float den = r_at[0] - 2 * r_at[1] + r_at[2];   // parabolic peak interpolation
    float d = den != 0 ? 0.5f * (r_at[0] - r_at[2]) / den : 0.0f;
    if (d > 0.5f) d = 0.5f;
    if (d < -0.5f) d = -0.5f;
    c.hr_bpm = 60.0f * fs / ((float)best_lag + d);
    c.periodicity = best;
  }
  // motion: 1 s stretches whose swing is far from the typical swing
  size_t seg = (size_t)w, nseg = n / seg, bad = 0;
  if (nseg >= 5) {
    float* rngs = tmp;
    for (size_t s = 0; s < nseg; s++) {
      float mn = hp[s * seg], mx = mn;
      for (size_t i = s * seg; i < (s + 1) * seg; i++) { mn = std::min(mn, hp[i]); mx = std::max(mx, hp[i]); }
      rngs[s] = mx - mn;
    }
    float* srt = tmp + nseg;
    memcpy(srt, rngs, nseg * sizeof(float));
    std::sort(srt, srt + nseg);
    float med = srt[nseg / 2];
    for (size_t s = 0; s < nseg; s++)
      if (rngs[s] > 2.5f * med || rngs[s] < 0.25f * med) bad++;
    c.artifact_pct = 100.0f * (float)bad / (float)nseg;
  }
  return c;
}

// Pre-check thresholds. Kept loose on purpose: the phone's quality gate is
// the strict one; these only catch what the wearer can fix right away.
static const float NO_FINGER_DC = 20000.0f;   // IR counts with nothing in the clip
static const float DARK_DC = 35000.0f;        // the recorder's lower settle bound
static const float MAX_DRIFT = 8.0f;          // %/min, as in ppg_calib.quality_gate
static const float MIN_PI = 0.1f;             // %, fingertip is usually 1-10
static const float MIN_PERIODICITY = 0.5f;
static const float MAX_ARTIFACT = 20.0f;      // %, as in quality_gate

inline uint16_t flagsFrom(const RawStats& ir, const Checks& c, double fs_raw) {
  uint16_t f = 0;
  float dc = (float)ir.mean();
  if (dc < NO_FINGER_DC) f |= proto::F_NO_FINGER;
  else if (dc < DARK_DC) f |= proto::F_TOO_DARK;
  if (ir.clipped) f |= proto::F_CLIPPED;
  if (fabs(ir.driftPctPerMin(fs_raw)) >= MAX_DRIFT) f |= proto::F_DRIFT;
  if (c.pi_pct < MIN_PI) f |= proto::F_WEAK_PULSE;
  if (c.periodicity < MIN_PERIODICITY || c.hr_bpm < 35 || c.hr_bpm > 200) f |= proto::F_NO_RHYTHM;
  if (c.artifact_pct >= MAX_ARTIFACT) f |= proto::F_ARTIFACT;
  return f;
}

// ----------------------------------------------------------------------------
// int16 packing, as vitaldb_fetch.quantise: offset = centre of the range,
// scale = range / 65000, q = round((x - offset) / scale) (round half to even).
// ----------------------------------------------------------------------------
inline void quantise(const float* y, size_t n, double base, uint8_t* dst,
                     float* scale_out, float* offset_out) {
  float lo = y[0], hi = y[0];
  for (size_t i = 1; i < n; i++) { lo = std::min(lo, y[i]); hi = std::max(hi, y[i]); }
  double off = 0.5 * ((double)lo + (double)hi);
  double sc = hi > lo ? ((double)hi - (double)lo) / 65000.0 : 1.0;
  for (size_t i = 0; i < n; i++) {
    double q = nearbyint(((double)y[i] - off) / sc);
    if (q > 32767) q = 32767;
    if (q < -32767) q = -32767;
    proto::put16(dst + 2 * i, (uint16_t)(int16_t)q);
  }
  *scale_out = (float)sc;
  *offset_out = (float)(base + off);
}

// ----------------------------------------------------------------------------
// One reading -> blob (see protocol.h). Everything except AGE and the CRC is
// final here; finalize() stamps those just before each send.
// ----------------------------------------------------------------------------
struct ReadingInfo {
  uint32_t id = 0, t_start = 0, uptime_s = 0;
  float fs_raw = 400.0f;
  uint16_t settle_s = 0, batt_mv = 0, fifo_ovf = 0, extra_flags = 0, max_gap_ms = 0, repaired = 0;
  uint8_t led_red = 0, led_ir = 0;
};

// Stamp how old the reading is (seconds) and recompute the CRC.
inline void finalizeBlob(uint8_t* blob, size_t len, uint32_t age_s) {
  proto::put32(blob + proto::O_AGE, age_s);
  proto::put32(blob + len - 4, proto::crc32(blob, len - 4));
}

inline size_t buildBlob(const ReadingInfo& ri, const RawStats& red, const RawStats& ir,
                        const float* y_red, double base_red, const float* y_ir, double base_ir,
                        size_t n, const Checks& c, uint8_t* out, size_t cap) {
  using namespace proto;
  size_t need = blobSize((uint16_t)n);
  if (n > 65535 || cap < need) return 0;
  memset(out, 0, HEADER_LEN);
  uint16_t flags = flagsFrom(ir, c, ri.fs_raw) | ri.extra_flags;
  put32(out + O_MAGIC, MAGIC);
  out[O_VERSION] = FORMAT_VERSION;
  out[O_HDRLEN] = HEADER_LEN;
  put16(out + O_FLAGS, flags);
  put32(out + O_ID, ri.id);
  put32(out + O_TSTART, ri.t_start);
  putf(out + O_FS_OUT, ri.fs_raw / DECIM);
  putf(out + O_FS_RAW, ri.fs_raw);
  put16(out + O_N, (uint16_t)n);
  out[O_NCH] = 2;
  out[O_REASON] = reasonFromFlags(flags);
  float sc, of;
  quantise(y_red, n, base_red, out + HEADER_LEN, &sc, &of);
  putf(out + O_RED_SCALE, sc); putf(out + O_RED_OFF, of);
  quantise(y_ir, n, base_ir, out + HEADER_LEN + 2 * n, &sc, &of);
  putf(out + O_IR_SCALE, sc); putf(out + O_IR_OFF, of);
  putf(out + O_DC_RED, (float)red.mean());
  putf(out + O_DC_IR, (float)ir.mean());
  putf(out + O_PI_IR, c.pi_pct);
  putf(out + O_HR, c.hr_bpm);
  putf(out + O_PERIODIC, c.periodicity);
  putf(out + O_DRIFT, (float)ir.driftPctPerMin(ri.fs_raw));
  putf(out + O_ARTIFACT, c.artifact_pct);
  put16(out + O_CLIP_IR, (uint16_t)std::min<uint32_t>(ir.clipped, 65535));
  put16(out + O_CLIP_RED, (uint16_t)std::min<uint32_t>(red.clipped, 65535));
  out[O_LED_RED] = ri.led_red;
  out[O_LED_IR] = ri.led_ir;
  put16(out + O_SETTLE_S, ri.settle_s);
  put16(out + O_BATT_MV, ri.batt_mv);
  put16(out + O_FIFO_OVF, ri.fifo_ovf);
  put32(out + O_UPTIME, ri.uptime_s);
  put16(out + O_MAX_GAP_MS, ri.max_gap_ms);
  put16(out + O_REPAIRED, ri.repaired);
  finalizeBlob(out, need, 0);
  return need;
}

}  // namespace dsp
