#!/usr/bin/env python3
"""
vitaldb_fetch.py -- build a PPG -> blood-pressure training set from VitalDB,
cut exactly the way your device samples: 30 s windows, one every 3 minutes.

Run this on YOUR PC (it needs internet access to api.vitaldb.net), in the
same folder as ppg_calib.py and ppg_model.py:

    py -3 -m pip install -U vitaldb numpy scipy pandas
    py -3 vitaldb_fetch.py --cases 200      # a first look: the test patients
    py -3 vitaldb_fetch.py                  # then everything (resumes)

Attach what it writes at the end:
    vitaldb_features_part1.npz, _part2.npz ...   (features, each < 20 MB)
    vitaldb_qa_waves_part1.npz                   (raw windows of ~2 % of
                                                  cases, so the features
                                                  can be checked here)

How it works
------------
  * Patients are taken in a fixed random order. The first --test-cases
    usable ones (default 400) are the HELD-OUT TEST SET: downloaded first,
    stored in their own files, never trained on. Doing them first means the
    test set exists however far the download gets.
  * Cases are downloaded in batches of --batch (default 200). After each
    batch your own device pipeline (ppg_calib + ppg_model) turns every
    window into features, and the waveforms are deleted. Disk use stays
    around 100-200 MB however many cases you fetch; the network transfer is
    what grows (VitalDB is ~95 GB in total for all signals of all cases;
    this reads only two of them).
  * Each recording is streamed into memory -- nothing large is saved.

What it does, per surgical case
-------------------------------
  * reads only two waveforms: SNUADC/PLETH (finger pulse oximeter
    plethysmogram, 500 Hz) and SNUADC/ART (radial arterial line, 500 Hz),
    plus the monitor's own beat-averaged SBP/DBP/MAP numbers for a
    cross-check
  * cuts a 30 s window every 3 minutes, like the device, over the whole
    recording, and keeps up to --max-windows (30) spread evenly over it
  * labels each window from the ARTERIAL LINE at the native 500 Hz:
    median beat SBP, median beat DBP, and the true time-averaged MAP
  * throws away windows whose label cannot be trusted: line flushes,
    zeroing, damping, implausible beats, unstable pressure, arrhythmia, and
    disagreement with the monitor's own numbers
  * throws away PPG windows that are missing, flat, clipped, or whose pulse
    rate does not match the arterial line
  * runs the device feature pipeline (the device's own quality verdict is
    stored too; the training applies it)

It is resumable: progress is saved in vitaldb_cache/. If it is interrupted,
run the same command again and it carries on where it stopped.

Data source: VitalDB open dataset. Cite in your report:
  Lee HC, Park Y, Yoon SB, et al. VitalDB, a high-fidelity multi-parameter
  vital signs database in surgical patients. Sci Data 9, 279 (2022).
"""

import argparse
import json
import os
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from fractions import Fraction

# Shared code (ppg_calib, ppg_model) sits beside this file, or in ../core when
# the project is laid out by segment (device / phone / cloud / core).
_CORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core")
if os.path.isdir(_CORE):
    sys.path.insert(0, os.path.abspath(_CORE))

import numpy as np

SCRIPT_VERSION = "vitaldb_fetch 2.2 2026-12-17"

PLETH = "SNUADC/PLETH"
ART = "SNUADC/ART"
MON = ["Solar8000/ART_SBP", "Solar8000/ART_DBP", "Solar8000/ART_MBP"]
WAVE_TRACKS = [PLETH, ART]
ALL_TRACKS = WAVE_TRACKS + MON

FS_OUT = 100            # stored PPG rate; analysis band tops out at 12 Hz
QA_ABP_PER_CASE = 2     # windows per case whose ABP is kept for visual QA


# ============================================================ ABP labelling
def _butter_lp(fs, fc, order=3):
    from scipy.signal import butter
    return butter(order, fc / (fs / 2), "low")


def label_abp(abp, fs, mon=None):
    """Label one window from the arterial line. Returns (labels, reason).

    labels is None when the window is rejected; reason says why, and the
    reasons are counted so you can report the attrition honestly.
    """
    from scipy.signal import filtfilt, find_peaks

    if not np.all(np.isfinite(abp)):
        return None, "abp_missing"
    # Below ~5 mmHg is a zeroing / open transducer; above 260 is a flush.
    if abp.min() < 5 or abp.max() > 260:
        return None, "abp_flush_or_zero"
    if np.std(abp) < 4:
        return None, "abp_flat"

    b, a = _butter_lp(fs, 8.0)
    lp = filtfilt(b, a, abp)
    spread = float(np.percentile(lp, 95) - np.percentile(lp, 5))
    if spread < 12:
        return None, "abp_damped"

    pk, _ = find_peaks(lp, distance=int(0.33 * fs), prominence=0.4 * spread)
    if len(pk) < 12:
        return None, "abp_few_beats"

    rr = np.diff(pk) / fs
    rr_med = float(np.median(rr))
    hr = 60.0 / rr_med
    if not (35.0 <= hr <= 160.0):
        return None, "abp_hr_out_of_range"
    # Missed/extra beats or arrhythmia: many intervals far from the median.
    if np.mean(np.abs(rr / rr_med - 1.0) > 0.30) > 0.15:
        return None, "abp_irregular"

    # Values are read from a 20 Hz low-passed trace (monitors filter ABP in
    # the 12-40 Hz range): wide enough to keep the systolic peak, narrow
    # enough that sample noise does not bias the beat minimum downwards.
    # The 8 Hz trace is used only to FIND the beats.
    b20, a20 = _butter_lp(fs, 20.0)
    v = filtfilt(b20, a20, abp)
    w = max(1, int(0.025 * fs))
    sbp = np.array([v[max(0, p - w):p + w + 1].max() for p in pk[1:]])
    dbp = np.array([v[p0:p1].min() for p0, p1 in zip(pk[:-1], pk[1:])])
    valid = ((sbp >= 60) & (sbp <= 230) & (dbp >= 25) & (dbp <= 140)
             & (sbp - dbp >= 15))
    if valid.mean() < 0.90:
        return None, "abp_implausible_beats"
    sbp, dbp = sbp[valid], dbp[valid]

    # Stable enough that "the BP of this window" is one number.
    h = len(sbp) // 2
    if abs(np.median(sbp[:h]) - np.median(sbp[h:])) > 12:
        return None, "abp_unstable"
    sbp_sd = float(1.4826 * np.median(np.abs(sbp - np.median(sbp))))
    if sbp_sd > 10:
        return None, "abp_noisy"

    lab = {
        "sbp": float(np.median(sbp)),
        "dbp": float(np.median(dbp)),
        "map": float(np.mean(abp)),           # true time-averaged mean
        "hr_abp": hr,
        "sbp_sd": sbp_sd,
        "n_beats": float(len(sbp)),
    }
    if not (lab["dbp"] < lab["map"] < lab["sbp"]):
        return None, "abp_inconsistent"

    # Cross-check against the monitor's own beat-averaged numbers.
    lab["sbp_mon"] = lab["dbp_mon"] = lab["map_mon"] = np.nan
    if mon is not None:
        for key, col in (("sbp_mon", 0), ("dbp_mon", 1), ("map_mon", 2)):
            v = mon[:, col]
            v = v[np.isfinite(v)]
            if len(v):
                lab[key] = float(np.median(v))
        if np.isfinite(lab["sbp_mon"]) and abs(lab["sbp"] - lab["sbp_mon"]) > 15:
            return None, "abp_monitor_disagrees"
        if np.isfinite(lab["dbp_mon"]) and abs(lab["dbp"] - lab["dbp_mon"]) > 12:
            return None, "abp_monitor_disagrees"
    return lab, "ok"


# ============================================================ PPG pre-check
def ppg_precheck(ppg, fs, hr_abp):
    """Cheap checks only. The real gate is the device pipeline, applied at
    training time, so this only removes windows that are obviously broken."""
    from scipy.signal import butter, filtfilt, welch

    if not np.all(np.isfinite(ppg)):
        return "ppg_missing"
    rng = float(ppg.max() - ppg.min())
    if rng <= 0:
        return "ppg_flat"
    # Clipping = MANY BEATS hitting the same rail value. Counting samples
    # near the extremes is wrong: a quantised trough, or a long flat
    # diastolic floor, puts lots of samples at the window minimum without
    # any clipping. Here each ~1 s slice (about one beat) is asked whether it
    # touches the global max or min exactly; a clipped signal does so in
    # most slices, an unclipped one in only one or two.
    tol = 1e-6 * rng
    k = int(fs)
    sl = [ppg[i:i + k] for i in range(0, len(ppg) - k + 1, k)]
    top = np.mean([s_.max() >= ppg.max() - tol for s_ in sl])
    bot = np.mean([s_.min() <= ppg.min() + tol for s_ in sl])
    if max(top, bot) > 0.30:
        return "ppg_clipped"

    b1, a1 = butter(2, 0.4 / (fs / 2), "high")
    b2, a2 = butter(4, 12.0 / (fs / 2), "low")
    x = filtfilt(b2, a2, filtfilt(b1, a1, ppg))
    f, P = welch(x, fs=fs, nperseg=min(len(x), int(16 * fs)))
    band = (f > 0.5) & (f < 3.0)
    if not band.any() or P[band].max() <= 0:
        return "ppg_no_pulse"
    f0 = float(f[band][np.argmax(P[band])])
    hr_ppg = 60.0 * f0
    # Allow the spectral peak to land on the 2nd harmonic for slow rates.
    ok = any(abs(hr_ppg / (k * hr_abp) - 1.0) < 0.10 for k in (1, 2))
    if not ok:
        return "ppg_rate_mismatch"
    return "ok"


def decimate_to(x, fs_in, fs_out):
    from scipy.signal import resample_poly
    fr = Fraction(fs_out / fs_in).limit_denominator(1000)
    # padtype="line": the default zero-padding drags both ends of a window
    # with a DC level towards zero and plants a fake edge transient.
    return resample_poly(x, fr.numerator, fr.denominator, padtype="line")


def quantise(x):
    """float -> int16 with a per-window offset and scale (16-bit is far finer
    than float16, which would add audible noise to the second derivative)."""
    lo, hi = float(x.min()), float(x.max())
    off = 0.5 * (lo + hi)
    sc = (hi - lo) / 65000.0 if hi > lo else 1.0
    q = np.clip(np.round((x - off) / sc), -32767, 32767).astype(np.int16)
    return q, np.float32(sc), np.float32(off)


# ============================================================ one case
def _open_case(caseid, local_dir):
    import vitaldb
    if local_dir:
        path = os.path.join(local_dir, f"{caseid}.vital")
        return vitaldb.VitalFile(path, ALL_TRACKS)
    return vitaldb.VitalFile(int(caseid), ALL_TRACKS)


def process_case(caseid, opts):
    """Returns (caseid, status, payload). status: 'ok' | 'skip' | 'error'.
    'skip' is permanent (case unusable); 'error' is retried next run."""
    warnings.simplefilter("ignore")
    t_start = time.time()
    try:
        vf = _open_case(caseid, opts["local_dir"])
    except Exception as e:                       # network etc. -> retry later
        return caseid, "error", f"{type(e).__name__}: {e}"

    try:
        trk_names = set(vf.get_track_names())
        missing = [t for t in WAVE_TRACKS if t not in trk_names]
        if missing:
            return caseid, "skip", f"no track {', '.join(missing)}"

        srate = {}
        for t in WAVE_TRACKS:
            trk = vf.find_track(t)
            srate[t] = float(trk.srate) if trk is not None and trk.srate else 500.0
        if abs(srate[PLETH] - srate[ART]) > 1e-6:
            return caseid, "skip", "PLETH and ART at different rates"
        fs = srate[ART]

        # Native rate only: the library's own downsampling is nearest-sample
        # with no anti-alias filter, so we never ask it to resample.
        wav = vf.to_numpy(WAVE_TRACKS, 1.0 / fs)
        ppg_all = wav[:, 0].astype(np.float64)
        abp_all = wav[:, 1].astype(np.float64)
        mon_all = None
        if all(t in trk_names for t in MON):
            mon_all = vf.to_numpy(MON, 1.0).astype(np.float64)
        del wav, vf

        both = np.isfinite(ppg_all) & np.isfinite(abp_all)
        if both.sum() < opts["win"] * fs:
            return caseid, "skip", "no overlap of PLETH and ART"
        first = int(np.argmax(both))
        last = len(both) - int(np.argmax(both[::-1]))

        n_win = int(opts["win"] * fs)
        step = int(opts["period"] * fs)
        reasons = {}
        rows, ppgs = [], []
        abp_keep = {}
        for s in range(first, last - n_win + 1, step):
            e = s + n_win
            abp = abp_all[s:e]
            mon = None
            if mon_all is not None:
                ms, me = int(s / fs), int(np.ceil(e / fs))
                mon = mon_all[ms:me]
            lab, why = label_abp(abp, fs, mon)
            if lab is None:
                reasons[why] = reasons.get(why, 0) + 1
                continue
            ppg = ppg_all[s:e]
            why = ppg_precheck(ppg, fs, lab["hr_abp"])
            if why != "ok":
                reasons[why] = reasons.get(why, 0) + 1
                continue
            lab["t0_s"] = s / fs
            rows.append(lab)
            ppgs.append(decimate_to(ppg, fs, FS_OUT))
            abp_keep[len(rows) - 1] = (s, e)
            reasons["ok"] = reasons.get("ok", 0) + 1

        if not rows:
            return caseid, "skip", {"reason": "no usable windows",
                                    "reasons": reasons}

        # Cap per case, evenly spread in time, so long operations do not
        # dominate and every case contributes its whole time course.
        idx = np.arange(len(rows))
        if len(rows) > opts["max_windows"]:
            idx = np.unique(np.round(np.linspace(0, len(rows) - 1,
                                                 opts["max_windows"])).astype(int))
            reasons["capped"] = len(rows) - len(idx)
        rows = [rows[i] for i in idx]
        ppgs = [ppgs[i] for i in idx]
        src = [abp_keep[i] for i in idx]

        L = int(round(opts["win"] * FS_OUT))
        P = np.zeros((len(ppgs), L), np.int16)
        sc = np.zeros(len(ppgs), np.float32)
        of = np.zeros(len(ppgs), np.float32)
        for i, p in enumerate(ppgs):
            p = p[:L] if len(p) >= L else np.pad(p, (0, L - len(p)), mode="edge")
            P[i], sc[i], of[i] = quantise(p)

        # ABP of every kept window at 100 Hz: if the labelling rules ever
        # change, the labels can be recomputed without downloading again.
        qa_sel = list(range(len(rows)))
        QA = np.zeros((len(qa_sel), L), np.int16)
        for j, i in enumerate(qa_sel):
            s, e = src[i]
            a = decimate_to(abp_all[s:e], fs, FS_OUT)[:L]
            QA[j, :len(a)] = np.clip(np.round(a * 10), -32767, 32767).astype(np.int16)

        out = {
            "caseid": np.full(len(rows), int(caseid), np.int32),
            "ppg": P, "ppg_scale": sc, "ppg_offset": of,
            "qa_abp": QA, "qa_row": np.array(qa_sel, np.int32),
            "reasons": json.dumps(reasons),
            "native_fs": np.float32(fs),
        }
        for k in ("t0_s", "sbp", "dbp", "map", "hr_abp", "sbp_sd", "n_beats",
                  "sbp_mon", "dbp_mon", "map_mon"):
            out[k] = np.array([r[k] for r in rows], np.float32)
        out["elapsed_s"] = np.float32(time.time() - t_start)
        return caseid, "ok", out
    except MemoryError:
        return caseid, "error", "MemoryError (try --workers 1)"
    except Exception as e:
        return caseid, "skip", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"


# ============================================================ case selection
def load_clinical(cache_dir, local_dir):
    import pandas as pd
    path = os.path.join(cache_dir, "clinical.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        if len(df) > 0 and "caseid" in df.columns:
            return df
    if local_dir:
        p = os.path.join(local_dir, "clinical.csv")
        df = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
    else:
        # NOT vitaldb.load_clinical_data(): with no arguments it filters by an
        # empty case list and returns an empty table (library bug).
        df = pd.read_csv("https://api.vitaldb.net/cases")
        if len(df) == 0 or "caseid" not in df.columns:
            raise RuntimeError("VitalDB clinical table came back empty")
    df.to_csv(path, index=False)
    return df


def candidate_cases(clin, cache_dir, local_dir, min_age):
    """Cases that have both waveforms, filtered to adults under general
    anaesthesia (the arterial line is reliable and the case is long)."""
    import pandas as pd
    cand = None
    path = os.path.join(cache_dir, "candidates.json")
    if os.path.exists(path):
        with open(path) as fh:
            cand = set(json.load(fh))
    elif local_dir:
        cand = set(int(os.path.splitext(f)[0]) for f in os.listdir(local_dir)
                   if f.endswith(".vital") and os.path.splitext(f)[0].isdigit())
    else:
        try:
            import vitaldb
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cand = set(int(c) for c in vitaldb.find_cases([PLETH, ART]))
        except Exception as e:
            print(f"  (track index unavailable: {e}; will check each case "
                  f"as it downloads -- slower)")
            cand = None
        if cand is not None:
            with open(path, "w") as fh:
                json.dump(sorted(cand), fh)

    if len(clin) and "caseid" in clin.columns:
        c = clin.copy()
        keep = pd.Series(True, index=c.index)
        if "age" in c.columns:
            keep &= pd.to_numeric(c["age"], errors="coerce") >= min_age
        if "caseend" in c.columns:
            keep &= pd.to_numeric(c["caseend"], errors="coerce") >= 3600
        ids = set(int(x) for x in c.loc[keep, "caseid"])
        cand = ids if cand is None else (cand & ids)
    if cand is None:
        raise SystemExit("could not determine any candidate cases")
    return sorted(cand)


# ============================================================ merge / write
DEMO_COLS = ["age", "sex", "height", "weight", "bmi", "asa", "preop_htn",
             "preop_dm", "anestart", "aneend", "opstart", "opend", "caseend",
             "department", "optype", "ane_type", "position"]


def write_parts(cache_dir, clin, prefix, part_mb, args, verbose=True):
    import pandas as pd
    files = sorted(f for f in os.listdir(cache_dir)
                   if f.startswith("case_") and f.endswith(".npz"))
    if not files:
        print("nothing to write yet")
        return []

    out_dir = os.path.dirname(os.path.abspath(prefix))
    for old in os.listdir(out_dir):
        if old.startswith(os.path.basename(prefix) + "_part") and old.endswith(".npz"):
            os.remove(os.path.join(out_dir, old))

    groups, cur, cur_mb = [], [], 0.0
    for f in files:
        mb = os.path.getsize(os.path.join(cache_dir, f)) / 1e6
        if cur and cur_mb + mb > part_mb:
            groups.append(cur)
            cur, cur_mb = [], 0.0
        cur.append(f)
        cur_mb += mb
    if cur:
        groups.append(cur)

    clin_i = clin.set_index("caseid") if len(clin) and "caseid" in clin.columns else None
    written, total_w, total_c = [], 0, 0
    reasons_all = {}
    for gi, g in enumerate(groups, 1):
        parts = [dict(np.load(os.path.join(cache_dir, f), allow_pickle=False)) for f in g]
        out = {}
        for k in ("caseid", "t0_s", "sbp", "dbp", "map", "hr_abp", "sbp_sd",
                  "n_beats", "sbp_mon", "dbp_mon", "map_mon", "ppg_scale",
                  "ppg_offset"):
            out[k] = np.concatenate([p[k] for p in parts])
        out["ppg"] = np.concatenate([p["ppg"] for p in parts])
        # QA ABP rows -> global window index
        qa, qa_idx, base = [], [], 0
        for p in parts:
            pick = sorted(set([0, len(p["qa_row"]) - 1]))[:QA_ABP_PER_CASE]
            qa.append(p["qa_abp"][pick])
            qa_idx.append(p["qa_row"][pick] + base)
            base += len(p["caseid"])
            for k, v in json.loads(str(p["reasons"])).items():
                reasons_all[k] = reasons_all.get(k, 0) + v
        out["qa_abp_x10"] = np.concatenate(qa)
        out["qa_index"] = np.concatenate(qa_idx).astype(np.int32)

        ids = np.unique(out["caseid"])
        out["demo_caseid"] = ids.astype(np.int32)
        for col in DEMO_COLS:
            vals = []
            for cid in ids:
                v = np.nan
                if clin_i is not None and col in clin_i.columns and cid in clin_i.index:
                    v = clin_i.at[cid, col]
                vals.append(v)
            if col == "sex":
                out["demo_sex_male"] = np.array(
                    [1.0 if str(v).upper().startswith("M") else
                     (0.0 if str(v).upper().startswith("F") else np.nan)
                     for v in vals], np.float32)
            elif col in ("department", "optype", "ane_type", "position"):
                out["demo_" + col] = np.array([str(v) for v in vals])
            else:
                out["demo_" + col] = pd.to_numeric(pd.Series(vals),
                                                   errors="coerce").to_numpy(np.float32)
        out["fs"] = np.float32(FS_OUT)
        out["win_s"] = np.float32(args.win)
        out["period_s"] = np.float32(args.period)
        out["meta"] = np.array(json.dumps({
            "script": SCRIPT_VERSION,
            "created": datetime.now().isoformat(timespec="seconds"),
            "vitaldb_version": _vitaldb_version(),
            "part": gi, "parts": len(groups),
            "args": {k: v for k, v in vars(args).items()},
        }))
        name = f"{prefix}_part{gi}.npz"
        np.savez_compressed(name, **out)
        written.append(name)
        total_w += len(out["caseid"])
        total_c += len(ids)
        print(f"  wrote {name}: {len(ids)} cases, {len(out['caseid'])} windows, "
              f"{os.path.getsize(name)/1e6:.1f} MB")

    with open(f"{prefix}_summary.json", "w") as fh:
        json.dump({"cases": total_c, "windows": total_w,
                   "window_outcomes": reasons_all, "parts": written}, fh, indent=2)
    if verbose:
        print(f"\n  total: {total_c} cases, {total_w} windows")
        print("  window outcomes (all cases):")
        for k, v in sorted(reasons_all.items(), key=lambda kv: -kv[1]):
            print(f"    {k:28s} {v}")
    return written


def _vitaldb_version():
    try:
        from importlib.metadata import version
        return version("vitaldb")
    except Exception:
        return "unknown"


# ============================================================ features
CASE_COLS = ["asa", "preop_htn", "preop_dm", "anestart", "opstart", "opend",
             "caseend"]
CASE_TEXT = ["department", "optype", "position"]


def _demo_for(clin_i, cid):
    def g(col):
        if clin_i is None or col not in clin_i.columns or cid not in clin_i.index:
            return np.nan
        return clin_i.at[cid, col]
    sex = str(g("sex")).upper()
    num = lambda v: float(v) if v is not None and str(v) not in ("", "nan") and \
        _isnum(v) else np.nan
    return {
        "age": num(g("age")),
        "sex_male": 1.0 if sex.startswith("M") else (0.0 if sex.startswith("F") else np.nan),
        "height_cm": num(g("height")),
        "weight_kg": num(g("weight")),
        "bmi": num(g("bmi")),
        "case": {c: num(g(c)) for c in CASE_COLS},
        "text": {c: str(g(c)) for c in CASE_TEXT},
    }


def _isnum(v):
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def _feat_job(a):
    q, sc, of, height = a
    import ppg_model as pm
    sig = q.astype(np.float64) * float(sc) + float(of)
    w = pm.analyse_window(sig, FS_OUT, clipped=0, height_cm=height)
    S = pm.shape_vector(w["feats"]) if w["feats"] else np.full(len(pm.SHAPE_FEATURES), np.nan)
    T = w["template"] if w["template"] is not None else np.full(pm.N_TEMPLATE, np.nan)
    qq = w["quality"]
    Q = [qq.get(k, np.nan) for k in Q_NAMES]
    return bool(w["ok"]), (w["reason"] or "ok"), S, T, Q


Q_NAMES = ["consistency", "beats_kept", "harmonics", "artifact_pct", "polarity"]
LABELS = ["t0_s", "sbp", "dbp", "map", "hr_abp", "sbp_sd", "n_beats",
          "sbp_mon", "dbp_mon", "map_mon"]


WAVE_DIRS = ("", "waves", "qa_waves")


def find_case_file(cache_dir, cid):
    for sub in WAVE_DIRS:
        p = os.path.join(cache_dir, sub, f"case_{cid:04d}.npz")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no waveforms stored for case {cid}")


def dir_bytes(path):
    tot = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return tot


def featurize_batch(case_ids, status, cache_dir, feat_dir, batch_no, clin,
                    workers):
    """Run the DEVICE feature pipeline on one batch of cached cases and save
    a compact feature file. The waveforms can then be deleted."""
    import ppg_model as pm
    clin_i = clin.set_index("caseid") if len(clin) and "caseid" in clin.columns else None
    rows = {k: [] for k in LABELS}
    caseid, split, jobs, D = [], [], [], []
    case_tab = {"caseid": [], **{c: [] for c in CASE_COLS}, **{c: [] for c in CASE_TEXT}}
    reasons = {}
    for cid in case_ids:
        d = np.load(find_case_file(cache_dir, cid), allow_pickle=False)
        dm = _demo_for(clin_i, cid)
        n = len(d["caseid"])
        for k in LABELS:
            rows[k].append(d[k])
        caseid.append(d["caseid"])
        split.append(np.full(n, 1 if status[str(cid)].get("split") == "test" else 0, np.uint8))
        hist = {"htn": dm["case"].get("preop_htn", np.nan), "dm": dm["case"].get("preop_dm", np.nan)}
        D.append(np.tile([{"age": dm["age"], "sex_male": dm["sex_male"],
                           "height_cm": dm["height_cm"], "weight_kg": dm["weight_kg"],
                           "bmi": dm["bmi"]}.get(k, hist.get(k, np.nan))
                          for k in pm.DEMO_FEATURES], (n, 1)))
        for i in range(n):
            jobs.append((d["ppg"][i], d["ppg_scale"][i], d["ppg_offset"][i],
                         dm["height_cm"]))
        case_tab["caseid"].append(cid)
        for c in CASE_COLS:
            case_tab[c].append(dm["case"][c])
        for c in CASE_TEXT:
            case_tab[c].append(dm["text"][c])
        for k, v in json.loads(str(d["reasons"])).items():
            reasons[k] = reasons.get(k, 0) + v

    t0 = time.time()
    if workers > 1 and len(jobs) > 200:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            res = pool.map(_feat_job, jobs, chunksize=32)
    else:
        res = [_feat_job(j) for j in jobs]
    out = {k: np.concatenate(v).astype(np.float32) for k, v in rows.items()}
    out.update({
        "caseid": np.concatenate(caseid).astype(np.int32),
        "split_test": np.concatenate(split),
        "batch": np.full(len(jobs), batch_no, np.int16),
        "D": np.vstack(D).astype(np.float32),
        "ok": np.array([r[0] for r in res]),
        "reason": np.array([r[1] for r in res]),
        "S": np.array([r[2] for r in res], np.float32),
        "T": np.array([r[3] for r in res], np.float32),
        "Q": np.array([r[4] for r in res], np.float32),
        "shape_names": np.array(pm.SHAPE_FEATURES),
        "demo_names": np.array(pm.DEMO_FEATURES),
        "q_names": np.array(Q_NAMES),
        "feature_version": np.array(pm.FEATURE_VERSION),
        "n_template": np.int32(pm.N_TEMPLATE),
        "download_outcomes": np.array(json.dumps(reasons)),
        "case_caseid": np.array(case_tab["caseid"], np.int32),
    })
    for c in CASE_COLS:
        out["case_" + c] = np.array(case_tab[c], np.float32)
    for c in CASE_TEXT:
        out["case_" + c] = np.array(case_tab[c])
    import scipy
    out["meta"] = np.array(json.dumps({
        "script": SCRIPT_VERSION, "batch": batch_no,
        "created": datetime.now().isoformat(timespec="seconds"),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "vitaldb": _vitaldb_version(), "python": sys.version.split()[0],
    }))
    os.makedirs(feat_dir, exist_ok=True)
    path = os.path.join(feat_dir, f"batch_{batch_no:03d}.npz")
    np.savez_compressed(path + ".tmp.npz", **out)
    os.replace(path + ".tmp.npz", path)
    n_ok = int(out["ok"].sum())
    print(f"  -> batch {batch_no}: {len(case_ids)} cases, {len(jobs)} windows, "
          f"{n_ok} pass the device gate  ({time.time()-t0:.0f} s, "
          f"{os.path.getsize(path)/1e6:.1f} MB)")
    return path


def pack_features(feat_dir, prefix, part_mb):
    """Merge the per-batch feature files into a few attachable files."""
    files = sorted(f for f in os.listdir(feat_dir)
                   if f.startswith("batch_") and f.endswith(".npz"))
    if not files:
        return []
    out_dir = os.path.dirname(os.path.abspath(prefix))
    for old in os.listdir(out_dir):
        if old.startswith(os.path.basename(prefix) + "_part") and old.endswith(".npz"):
            os.remove(os.path.join(out_dir, old))
    groups, cur, mb = [], [], 0.0
    for f in files:
        m = os.path.getsize(os.path.join(feat_dir, f)) / 1e6
        if cur and mb + m > part_mb:
            groups.append(cur)
            cur, mb = [], 0.0
        cur.append(f)
        mb += m
    if cur:
        groups.append(cur)
    written = []
    for gi, g in enumerate(groups, 1):
        parts = [dict(np.load(os.path.join(feat_dir, f), allow_pickle=False)) for f in g]
        ver = {str(p["feature_version"]) for p in parts}
        if len(ver) > 1:
            raise SystemExit(f"feature files from different versions {ver}: "
                             f"delete {feat_dir} and re-run")
        # batches written before 2.2 hold five demographic columns: widen
        # them with the history columns from their own per-case table
        import ppg_model as pm
        for p_ in parts:
            names = [str(x) for x in p_["demo_names"]][:p_["D"].shape[1]]
            if names != list(pm.DEMO_FEATURES):
                Dn = np.full((len(p_["D"]), len(pm.DEMO_FEATURES)), np.nan, np.float32)
                for j, k in enumerate(pm.DEMO_FEATURES):
                    if k in names:
                        Dn[:, j] = p_["D"][:, names.index(k)]
                    elif f"case_preop_{k}" in p_:
                        tab = dict(zip(p_["case_caseid"].tolist(),
                                       p_[f"case_preop_{k}"].tolist()))
                        Dn[:, j] = [tab.get(int(c), np.nan) for c in p_["caseid"]]
                p_["D"], p_["demo_names"] = Dn, np.array(pm.DEMO_FEATURES)
        out = {}
        for k, v in parts[0].items():
            if v.ndim >= 1 and k not in ("shape_names", "demo_names", "q_names"):
                out[k] = np.concatenate([p[k] for p in parts])
            else:
                out[k] = v
        out["meta"] = np.array(json.dumps([json.loads(str(p["meta"])) for p in parts]))
        out["download_outcomes"] = np.array(json.dumps(
            [json.loads(str(p["download_outcomes"])) for p in parts]))
        name = f"{prefix}_part{gi}.npz"
        np.savez_compressed(name, **out)
        written.append(name)
        print(f"  wrote {name}: {len(np.unique(out['caseid']))} cases, "
              f"{len(out['caseid'])} windows, {os.path.getsize(name)/1e6:.1f} MB")
    return written


# ============================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, default=0,
                    help="stop after this many usable cases (default 0 = all)")
    ap.add_argument("--batch", type=int, default=200,
                    help="cases per batch: features are extracted and the "
                         "waveforms deleted after every batch (default 200)")
    ap.add_argument("--test-cases", type=int, default=400,
                    help="held-out test patients, chosen at random and "
                         "downloaded FIRST (default 400)")
    ap.add_argument("--win", type=float, default=30.0, help="window length, s")
    ap.add_argument("--period", type=float, default=180.0,
                    help="one window every this many seconds (device: 180)")
    ap.add_argument("--max-windows", type=int, default=60,
                    help="cap per case, spread evenly over the case (60 = "
                         "3 hours at one reading per 3 min)")
    ap.add_argument("--workers", type=int, default=3,
                    help="parallel downloads (each needs ~0.5 GB RAM)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--min-age", type=float, default=18)
    ap.add_argument("--out", default="vitaldb_features", help="output prefix")
    ap.add_argument("--cache", default="vitaldb_cache")
    ap.add_argument("--part-mb", type=float, default=20.0,
                    help="max size of each file to attach")
    ap.add_argument("--disk-gb", type=float, default=4.0,
                    help="most disk this may use at any moment (default 4). "
                         "Trimmed waveforms are KEPT while they fit, so the "
                         "features can be recomputed later without "
                         "downloading again; beyond that they are deleted "
                         "after each batch")
    ap.add_argument("--refeaturize", action="store_true",
                    help="recompute all features with the current scripts: "
                         "from kept waveforms where possible, re-downloading "
                         "only the cases whose waveforms were deleted")
    ap.add_argument("--qa-every", type=int, default=50,
                    help="always keep the waveforms of every Nth case, for "
                         "checking (default 50 -> about 2 percent)")
    ap.add_argument("--pack", action="store_true",
                    help="only (re)write the files to attach, from what is done")
    ap.add_argument("--retry-skipped", action="store_true")
    ap.add_argument("--local", default=None,
                    help="read <caseid>.vital files from this folder instead "
                         "of downloading (for testing)")
    args = ap.parse_args()

    if sys.version_info < (3, 10):
        raise SystemExit("vitaldb needs Python 3.10 or newer -- run with py -3")
    try:
        import vitaldb  # noqa: F401
        import scipy    # noqa: F401
        import pandas   # noqa: F401
    except ImportError as e:
        raise SystemExit(f"missing package ({e.name}). Run:\n"
                         f"  py -3 -m pip install -U vitaldb numpy scipy pandas")
    try:
        import ppg_model  # noqa: F401
    except ImportError as e:
        raise SystemExit(f"{e}\nput ppg_calib.py and ppg_model.py in the same "
                         f"folder as this script -- the features are computed "
                         f"with your device's own code")
    v = _vitaldb_version()
    try:
        if tuple(int(x) for x in v.split(".")[:2]) < (1, 7):
            raise SystemExit(
                f"vitaldb {v} is too old: versions before 1.7 read a per-track "
                f"CSV API that can be time-shifted between tracks. Run:\n"
                f"  py -3 -m pip install -U vitaldb")
    except ValueError:
        pass

    os.makedirs(args.cache, exist_ok=True)
    feat_dir = os.path.join(args.cache, "features")
    qa_dir = os.path.join(args.cache, "qa_waves")
    waves_dir = os.path.join(args.cache, "waves")
    print(f"{SCRIPT_VERSION}   vitaldb {v}")
    print("loading clinical table ...")
    clin = load_clinical(args.cache, args.local)

    status_path = os.path.join(args.cache, "status.json")
    status = {}
    if os.path.exists(status_path):
        with open(status_path) as fh:
            status = json.load(fh)

    def save_status():
        tmp = status_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(status, fh, indent=1)
        os.replace(tmp, status_path)

    def finish():
        print("\nwriting the files to attach ...")
        written = pack_features(feat_dir, args.out, args.part_mb)
        if os.path.isdir(qa_dir) and any(f.endswith(".npz") for f in os.listdir(qa_dir)):
            written += write_parts(qa_dir, clin, "vitaldb_qa_waves", args.part_mb,
                                   args, verbose=False)
        n_ok = sum(1 for s in status.values() if s["status"] == "ok")
        n_test = sum(1 for s in status.values() if s.get("split") == "test")
        print(f"\n  {n_ok} usable cases so far ({n_test} held out for testing)")
        if written:
            print("\nAttach these files:")
            for w in written:
                print("   ", os.path.abspath(w))

    if args.pack:
        finish()
        return

    print("finding cases with finger PLETH + arterial line ...")
    cand = candidate_cases(clin, args.cache, args.local, args.min_age)
    rng = np.random.default_rng(args.seed)
    order = [int(c) for c in rng.permutation(cand)]   # random, reproducible
    print(f"  {len(cand)} candidate cases")

    opts = {"win": args.win, "period": args.period,
            "max_windows": args.max_windows, "local_dir": args.local}
    n_ok = lambda: sum(1 for s in status.values() if s["status"] == "ok")
    n_test = lambda: sum(1 for s in status.values() if s.get("split") == "test")
    limit = args.cases if args.cases > 0 else len(order)
    unfeaturized = lambda: [int(c) for c, s in status.items()
                            if s["status"] == "ok" and not s.get("featurized")]

    if args.refeaturize:
        import shutil
        shutil.rmtree(feat_dir, ignore_errors=True)
        n_local = n_redo = 0
        for c, st in status.items():
            if st["status"] != "ok":
                continue
            st["batch_prev"] = st.pop("batch", 0)
            st["featurized"] = False
            try:
                find_case_file(args.cache, int(c))
                n_local += 1
            except FileNotFoundError:
                st["status"] = "redo"           # split is kept
                n_redo += 1
        save_status()
        print(f"  refeaturize: {n_local} cases from kept waveforms, "
              f"{n_redo} to download again")

    todo = [c for c in order if str(c) not in status
            or status[str(c)]["status"] in ("error", "redo")
            or (status[str(c)]["status"] == "skip" and args.retry_skipped)]
    print(f"  {n_ok()} usable cases already done, {len(todo)} cases left to try\n")

    # Room to leave free for the batch being downloaded and the output files.
    reserve = 0.5e9
    budget = args.disk_gb * 1e9

    def flush_batch(ids):
        ids = list(ids)
        if not ids:
            return
        b = 1 + max([s.get("batch", 0) for s in status.values()] + [0])
        featurize_batch(ids, status, args.cache, feat_dir, b, clin, args.workers)
        used = dir_bytes(args.cache)
        for cid in ids:
            st = status[str(cid)]
            st["featurized"] = True
            st["batch"] = b
            src = os.path.join(args.cache, f"case_{cid:04d}.npz")
            if not os.path.exists(src):          # already in waves/ or qa_waves/
                continue
            keep_qa = (cid % args.qa_every == 0) if args.qa_every > 0 else False
            if keep_qa:
                os.makedirs(qa_dir, exist_ok=True)
                os.replace(src, os.path.join(qa_dir, f"case_{cid:04d}.npz"))
                st["wave"] = "qa"
            elif used < budget - reserve:
                os.makedirs(waves_dir, exist_ok=True)
                os.replace(src, os.path.join(waves_dir, f"case_{cid:04d}.npz"))
                st["wave"] = "kept"
            else:
                used -= os.path.getsize(src)
                os.remove(src)
                st["wave"] = "deleted"
        save_status()
        kept = sum(1 for s_ in status.values() if s_.get("wave") in ("kept", "qa"))
        print(f"     disk: {dir_bytes(args.cache)/1e9:.2f} GB used of {args.disk_gb:.1f}; "
              f"waveforms kept for {kept} cases")

    def flush_ready(final=False):
        """Test and training cases always go into separate batch files,
        each at most --batch cases."""
        pend = unfeaturized()
        key = lambda c: (status[str(c)].get("batch_prev", 0), c)
        tst = sorted([c for c in pend if status[str(c)].get("split") == "test"], key=key)
        trn = sorted([c for c in pend if status[str(c)].get("split") != "test"], key=key)
        if tst and (final or len(tst) >= args.batch or n_test() >= args.test_cases):
            for i in range(0, len(tst), args.batch):
                flush_batch(tst[i:i + args.batch])
        while len(trn) >= args.batch or (final and trn):
            flush_batch(trn[:args.batch])
            trn = trn[args.batch:]

    # Anything cached by an interrupted earlier run gets featurized first.
    flush_ready()

    t_start = time.time()
    tried = 0
    it = iter(todo)
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        running = {}

        def submit_more():
            while len(running) < max(1, args.workers) and \
                    n_ok() + len(running) < limit:
                try:
                    cid = next(it)
                except StopIteration:
                    return
                running[ex.submit(process_case, cid, opts)] = cid
        submit_more()
        try:
            while running:
                fut = next(as_completed(list(running)))
                cid = running.pop(fut)
                tried += 1
                try:
                    cid, st, payload = fut.result()
                except Exception as e:
                    st, payload = "error", f"worker crashed: {e}"
                if st == "ok":
                    path = os.path.join(args.cache, f"case_{cid:04d}.npz")
                    np.savez_compressed(path + ".tmp.npz", **payload)
                    os.replace(path + ".tmp.npz", path)
                    split = status.get(str(cid), {}).get("split") or \
                        ("test" if n_test() < args.test_cases else "train")
                    prev = status.get(str(cid), {}).get("batch_prev", 0)
                    status[str(cid)] = {"status": "ok", "split": split,
                                        "windows": int(len(payload["caseid"])),
                                        "batch_prev": prev}
                    el = time.time() - t_start
                    left = len(todo) - tried
                    print(f"[{n_ok():5d} usable] case {cid:5d} {split:5s}: "
                          f"{len(payload['caseid']):3d} windows "
                          f"({float(payload['elapsed_s']):.0f} s)  "
                          f"{left} cases left, ETA {el/tried*left/3600:.1f} h")
                else:
                    msg = payload if isinstance(payload, str) else payload.get("reason")
                    status[str(cid)] = {"status": st, "why": str(msg)[:300]}
                    if isinstance(payload, dict):
                        status[str(cid)]["reasons"] = payload.get("reasons", {})
                    print(f"               case {cid:5d}: {st} -- "
                          f"{str(msg).splitlines()[0][:80]}")
                save_status()
                flush_ready()
                submit_more()
        except KeyboardInterrupt:
            print("\ninterrupted -- progress is saved; run the same command to resume")
            for f in running:
                f.cancel()
            save_status()
            ex.shutdown(wait=False, cancel_futures=True)
            return

    flush_ready(final=True)
    n_err = sum(1 for s in status.values() if s["status"] == "error")
    if n_err:
        print(f"\n{n_err} cases hit download errors; re-running will retry them")
    finish()


if __name__ == "__main__":
    main()
