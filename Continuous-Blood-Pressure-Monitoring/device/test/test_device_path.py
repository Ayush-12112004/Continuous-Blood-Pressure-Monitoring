#!/usr/bin/env python3
"""
test_device_path.py -- does a reading that went through the CLIP give the same
answer as the same reading (ppg_model.WIN_S, 20 s) analysed from the raw 400 Hz capture on a PC?

    python test_device_path.py capture.csv out.blob out_float.csv start_s fs_raw [model.json personal.json]

Checks, in order:
  1. the blob decodes (magic, length, CRC) with the phone-side decoder
  2. the clip's 100 Hz output == scipy.signal.resample_poly(x, 1, 4, padtype="line")
  3. int16 packing == vitaldb_fetch.quantise (the training data's packing)
  4. the clip's DC / drift / clipping == ppg_calib's formulas on the raw window
  5. features, quality verdict and BP from the clip's reading vs from the raw window
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (os.path.join(ROOT, "phone"), os.path.join(ROOT, "core")):
    sys.path.insert(0, p)
import ppg_ble_receiver as rx          # noqa: E402
import ppg_calib as pc                 # noqa: E402
import ppg_model as pm                 # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

cap, blob_path, float_path, start_s, fs_raw = sys.argv[1:6]
start_s, fs_raw = float(start_s), float(fs_raw)
model_path = sys.argv[6] if len(sys.argv) > 6 else None
personal_path = sys.argv[7] if len(sys.argv) > 7 else None

red_all, ir_all, fs_hdr, meta, kind = pc.load_capture(cap)
first = int(start_s * fs_raw + 0.5)
r = rx.decode_blob(open(blob_path, "rb").read())
N = r["n"] * 4                      # the clip's reading length at 400 Hz (21 s by default)
raw_r, raw_i = red_all[first:first + N], ir_all[first:first + N]
ok = True


def check(name, cond, detail):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}: {detail}")


print(f"\n{os.path.basename(cap)}: reading {start_s:g} s + {N / 400:g} s, sensor {fs_raw} Hz")
check("blob decodes", len(raw_i) == N, f"n={r['n']}, id {r['id']}, CRC ok, flags {r['flag_names']}")

# 2. decimation
dev = np.loadtxt(float_path, delimiter=",", skiprows=1)
ref_r = resample_poly(raw_r, 1, 4, padtype="line")
ref_i = resample_poly(raw_i, 1, 4, padtype="line")
d = max(np.abs(dev[:, 0] - ref_r).max(), np.abs(dev[:, 1] - ref_i).max())
check("decimation == scipy resample_poly", d < 0.05,
      f"max |difference| {d:.4f} counts (signal swing {np.ptp(ref_i):.0f})")

# 3. packing
sys.path.insert(0, os.path.join(ROOT, "cloud"))
try:
    from vitaldb_fetch import quantise
except Exception:                         # flat layout
    sys.path.insert(0, ROOT)
    from vitaldb_fetch import quantise
q_i, sc_i, off_i = quantise(ref_i)
deq_ref = q_i.astype(np.float64) * sc_i + off_i
d = np.abs(r["ir"] - deq_ref).max()
check("int16 packing == vitaldb_fetch.quantise", d <= 1.01 * float(sc_i),
      f"max |difference| {d:.4f} counts = {d / float(sc_i):.2f} LSB (1 LSB = {float(sc_i):.4f})")

# 4. on-clip statistics vs ppg_calib's formulas
dc = float(raw_i.mean())
t = np.arange(len(raw_i)) / fs_raw
drift = 100.0 * float(np.polyfit(t, raw_i, 1)[0]) * 60.0 / dc
check("DC / drift / clipping", abs(r["dc_ir"] - dc) < 0.5 and abs(r["drift_pct_min"] - drift) < 0.01
      and r["clipped_ir"] == int((raw_i >= pc.FULL_SCALE).sum()),
      f"DC {r['dc_ir']:.1f} vs {dc:.1f}; drift {r['drift_pct_min']:+.4f} vs {drift:+.4f} %/min; "
      f"clipped {r['clipped_ir']}")
print(f"         clip pre-check: HR {r['hr_bpm']:.1f}, PI {r['pi_ir']:.2f}%, regularity "
      f"{r['periodicity']:.2f}, artifact {r['artifact_pct']:.0f}% -> {r['reason_text']}")

# 5. the analysis: raw 400 Hz window (PC path) vs the clip's 100 Hz reading
n30_raw = int(pm.WIN_S * fs_raw)          # one reading (20 s)
n30_dev = int(pm.WIN_S * r["fs_out"])
w_pc = pm.analyse_window(raw_i[:n30_raw], fs_raw, height_cm=175)
w_dev = pm.analyse_window(r["ir"][:n30_dev], r["fs_out"], height_cm=175)
check("quality gate agrees", w_pc["ok"] == w_dev["ok"],
      f"PC {'ok' if w_pc['ok'] else w_pc['reason']}, clip {'ok' if w_dev['ok'] else w_dev['reason']}; "
      f"consistency {w_pc['quality']['consistency']:.4f} vs {w_dev['quality']['consistency']:.4f}, "
      f"beats {w_pc['quality']['beats_kept']} vs {w_dev['quality']['beats_kept']}")
a, b = pm.shape_vector(w_pc["feats"]), pm.shape_vector(w_dev["feats"])
rows = []
for name, x, y in zip(pm.SHAPE_FEATURES, a, b):
    if np.isfinite(x) and np.isfinite(y):
        rows.append((name, x, y, abs(y - x) / max(abs(x), 1e-9)))
worst = sorted(rows, key=lambda r_: -r_[3])[:5]
med = np.median([r_[3] for r_ in rows])
print(f"         shape features: median relative difference {100 * med:.2f} %; largest:")
for name, x, y, rel in worst:
    print(f"           {name:20s} {x:10.4f} -> {y:10.4f}  ({100 * rel:.1f} %)")
tc = float(np.corrcoef(w_pc["template"], w_dev["template"])[0, 1])
check("beat template", tc > 0.999, f"correlation {tc:.6f}")

if model_path:
    m = pm.BPModel(model_path)
    demo = {"age": 23, "sex": "M", "height_cm": 175, "weight_kg": 70}
    cf_pc, cf_dev = m.predict_calfree(w_pc, demo), m.predict_calfree(w_dev, demo)
    msg = ", ".join(f"{t_.upper()} {cf_pc[t_][0]:.1f} vs {cf_dev[t_][0]:.1f}" for t_ in pm.TARGETS)
    diff = max(abs(cf_pc[t_][0] - cf_dev[t_][0]) for t_ in pm.TARGETS)
    check("calibration-free BP", diff < 3.0, msg + f" (max diff {diff:.1f} mmHg)")
    if personal_path:
        import json
        import tempfile
        d = json.load(open(personal_path))
        d["signal_path"] = pm.SIGNAL_PATH        # same anchors for both paths: fair comparison
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump(d, fh)
        anchors, _ = pc._load_personal(fh.name)
        stem = pc._base_id(os.path.splitext(os.path.basename(cap))[0])
        anchors = [a_ for a_ in anchors if pc._base_id(a_["id"]) != stem]
        ca_pc = m.predict_multi(w_pc, demo, anchors)
        ca_dev = m.predict_multi(w_dev, demo, anchors)
        msg = ", ".join(f"{t_.upper()} {ca_pc[t_][0]:.1f} vs {ca_dev[t_][0]:.1f}" for t_ in pm.TARGETS)
        diff = max(abs(ca_pc[t_][0] - ca_dev[t_][0]) for t_ in pm.TARGETS)
        check(f"calibrated BP ({len(anchors)} cuff readings)", diff < 3.0,
              msg + f" (max diff {diff:.1f} mmHg)")

print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
