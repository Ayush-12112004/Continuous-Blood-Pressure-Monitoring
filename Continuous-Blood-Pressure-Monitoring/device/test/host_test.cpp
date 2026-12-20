// host_test.cpp -- run the firmware's processing (dsp.h, protocol.h) on a PC.
//
// Feeds a recorded 400 Hz capture (ppg_record_v2 CSV: sample,t_s,red,ir)
// through EXACTLY the code the ESP32 runs, frame by frame, and writes the
// Bluetooth blob the board would send. test_device_path.py then checks it
// against scipy and against the phone-side decoders.
//
//   g++ -O2 -std=c++17 -I../ppg_ble_node host_test.cpp -o host_test
//   ./host_test capture.csv start_s read_s fs_raw out.blob out_float.csv
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "dsp.h"

int main(int argc, char** argv) {
  if (argc < 7) {
    fprintf(stderr, "usage: %s capture.csv start_s read_s fs_raw out.blob out_float.csv\n", argv[0]);
    return 2;
  }
  const char* path = argv[1];
  double start_s = atof(argv[2]);
  int read_s = atoi(argv[3]);
  float fs_raw = (float)atof(argv[4]);
  FILE* f = fopen(path, "r");
  if (!f) { perror(path); return 1; }
  std::vector<uint32_t> red, ir;
  char line[512];
  bool header_seen = false;
  while (fgets(line, sizeof line, f)) {
    if (line[0] == '#') continue;
    if (!header_seen) { header_seen = true; continue; }   // sample,t_s,red,ir
    long s; double t; unsigned long r, i;
    if (sscanf(line, "%ld,%lf,%lu,%lu", &s, &t, &r, &i) == 4) { red.push_back(r); ir.push_back(i); }
  }
  fclose(f);

  // the device discards 100 frames after freezing the LED current, then
  // records (read_s + 1) * 400 frames
  const int DISCARD = 100;
  size_t first = (size_t)(start_s * fs_raw + 0.5);
  size_t target = (size_t)(read_s + 1) * 400;
  if (first < (size_t)DISCARD || first + target > ir.size()) {
    fprintf(stderr, "capture too short (%zu frames)\n", ir.size());
    return 1;
  }
  size_t cap = target / dsp::DECIM + 16;
  std::vector<float> yr(cap), yi(cap), scratch(2 * cap);
  dsp::Decim4 dr, di;
  dsp::RawStats sr, si;
  dr.begin(yr.data(), cap);
  di.begin(yi.data(), cap);
  size_t discard = DISCARD, frames = 0;
  for (size_t k = first - DISCARD; frames < target; k++) {
    if (discard) { discard--; continue; }
    dr.push(red[k]); di.push(ir[k]);
    sr.push(red[k]); si.push(ir[k]);
    frames++;
  }
  size_t n = di.finish();
  dr.finish();
  dsp::Checks c = dsp::quickChecks(yi.data(), n, fs_raw / dsp::DECIM, (float)si.mean(), scratch.data());
  dsp::ReadingInfo ri;
  ri.id = 1234;
  ri.t_start = 0;            // never time-synced: the phone dates it from age_s
  ri.uptime_s = 77;
  ri.fs_raw = fs_raw;
  ri.settle_s = (uint16_t)start_s; ri.led_red = 0x7F; ri.led_ir = 0x3F;
  std::vector<uint8_t> blob(proto::blobSize((uint16_t)n));
  size_t len = dsp::buildBlob(ri, sr, si, yr.data(), dr.base(), yi.data(), di.base(), n, c,
                              blob.data(), blob.size());
  dsp::finalizeBlob(blob.data(), len, 5);
  FILE* o = fopen(argv[5], "wb");
  fwrite(blob.data(), 1, len, o);
  fclose(o);
  FILE* fl = fopen(argv[6], "w");
  fprintf(fl, "red,ir\n");
  for (size_t m = 0; m < n; m++)
    fprintf(fl, "%.6f,%.6f\n", (double)yr[m] + dr.base(), (double)yi[m] + di.base());
  fclose(fl);
  printf("frames %zu -> %zu samples, blob %zu bytes, first input frame %zu\n", frames, n, len, first);
  printf("dc_ir %.1f drift %+.3f %%/min clipped %u | PI %.3f%% HR %.2f regularity %.3f artifact %.1f%%\n",
         si.mean(), si.driftPctPerMin(fs_raw), si.clipped, c.pi_pct, c.hr_bpm, c.periodicity,
         c.artifact_pct);
  return 0;
}
