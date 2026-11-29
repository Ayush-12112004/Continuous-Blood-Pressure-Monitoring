#!/usr/bin/env python3
"""
ppg_calib.py -- persistent calibration database for PPG blood pressure work

    pip install pandas numpy scipy

    python ppg_calib.py scan .                   import a whole folder
    python ppg_calib.py scan . -r                and its subfolders
    python ppg_calib.py add capture.csv          import one file
    python ppg_calib.py set finger_ir --sbp 109 --dbp 68 --condition rest
    python ppg_calib.py list
    python ppg_calib.py fit --save
    python ppg_calib.py predict new_capture.csv
    python ppg_calib.py backup

    ML model trained on VitalDB (ppg_train.py -> ppg_bp_model.json):
    python ppg_calib.py profile --age 23 --sex M --height 175 --weight 70
    python ppg_calib.py predict-ml new_capture.csv --calib ppg2_finger_20261128
    python ppg_calib.py predict-ml new.csv --calib rest_0900 --calib stairs_0910 --calib eve_2100

    Your own labelled captures (cuff values in the file headers or labels.csv):
    python ppg_calib.py personalize ind_data_train --save
    python ppg_calib.py predict-ml new_recordings --out predictions.csv

BRINGING IN RECORDINGS YOU ALREADY HAVE

  'scan' walks a folder and imports every capture it finds, in either the
  v1 'raw' or v2 'red,ir' format. Anything that is not a capture is skipped,
  and one unreadable file never aborts the batch.

  Captures with no cuff reading are still worth importing: they carry signal
  quality, placement and firmware history, and 'set' attaches a reading
  later if you noted one down elsewhere. 'set' matches on any unique part of
  a capture id, so 'set finger_ir --sbp 109' is enough.

WHY THIS EXISTS

  Each capture is only useful paired with the cuff reading taken at the same
  moment. Those pairs accumulate slowly -- one per sitting, needing a cuff on
  the other arm -- and they are the scarce resource in this whole project.
  Features can always be recomputed from a CSV; a cuff reading that was never
  written down is gone.

  So this keeps everything on YOUR machine, in a plain CSV you can open in
  Excel, next to the raw captures. Nothing here depends on a chat session,
  a cloud service or this script still existing.

WHERE IT STORES

  By default, beside the capture files:
      ppg_calibration.csv       the database, one row per capture
      ppg_calibration.bak.csv   previous version, rewritten on every change

  Override with --db. Writes are atomic -- new content goes to a temp file
  which then replaces the original -- so an interrupted write cannot leave
  you with a half-written database.

WHAT IT STORES

  Per capture: every feature below, the cuff reading, the quality metrics
  that decide whether the row is trustworthy, and the provenance (firmware
  version, settle drift, channel, file path). The features are recomputed
  from the raw CSV, so if the extraction improves later you can rebuild the
  whole database with 'rebuild' without re-measuring anything.

FEATURES EXTRACTED  (standard pulse wave analysis set)

  timing      upstroke time, time to systolic peak, pulse width at 25/50/75 %
              of amplitude, dicrotic notch time, diastolic peak time
  shape       reflection index, augmentation index, crest time ratio,
              area ratio (inflection point area), rise/decay ratio
  APG         a b c d e wave amplitudes and times, b/a, c/a, d/a, e/a,
              and the ageing index (b-c-d-e)/a
  context     heart rate, HRV (SDNN, RMSSD), perfusion index, DC level,
              baseline drift, beat consistency, harmonics resolved

  Several of these are strongly correlated with each other. That is expected
  and is the model's problem, not the extractor's -- see 'fit'.
"""

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime

import numpy as np
try:
    import pandas as pd
except ImportError:      # the phone app runs only the signal code, which never uses pandas
    pd = None
from scipy.signal import butter, filtfilt, find_peaks, savgol_filter, welch
from scipy.stats import skew

# np.trapezoid is numpy >= 2.0; np.trapz is the same function on 1.x.
_trapz = getattr(np, "trapezoid", None) or np.trapz

FULL_SCALE = 262143
DB_NAME = "ppg_calibration.csv"

# Column order in the database. Kept explicit so the file stays readable and
# so a schema change is a visible edit rather than a silent reordering.
SCHEMA = [
    # provenance
    "capture_id", "added_at", "recorded_at", "source_file", "site", "channel",
    "board_fw", "recorder", "settle_drift", "notes",
    # reference
    "cuff_sbp", "cuff_dbp", "cuff_map", "cuff_hr", "condition",
    # quality -- decides whether the row is usable
    "quality_ok", "consistency", "beats_kept", "beats_total", "harmonics",
    "artifact_pct", "drift_pct_per_min", "clipped", "fs_hz", "duration_s",
    # signal level
    "dc_mean", "dc_pct_fs", "perfusion_index", "pulse_amplitude",
    # timing features (ms)
    "hr_bpm", "rr_ms", "sdnn_ms", "rmssd_ms",
    "upstroke_ms", "t_sys_peak_ms", "t_notch_ms", "t_dia_peak_ms",
    "width_25_ms", "width_50_ms", "width_75_ms", "decay_ms",
    # shape
    "reflection_index", "augmentation_index", "crest_time_ratio",
    "rise_decay_ratio", "ipa_ratio", "notch_height_ratio", "has_dia_peak",
    # APG
    "apg_a", "apg_b", "apg_c", "apg_d", "apg_e",
    "t_apg_a_ms", "t_apg_b_ms", "t_apg_c_ms", "t_apg_d_ms", "t_apg_e_ms",
    "ba_ratio", "ca_ratio", "da_ratio", "ea_ratio", "ageing_index",
]


# ============================================================ signal helpers
def bandpass(x, fs, lo=0.4, hi=12.0):
    b1, a1 = butter(2, lo / (fs / 2), "high")
    b2, a2 = butter(4, hi / (fs / 2), "low")
    return filtfilt(b2, a2, filtfilt(b1, a1, x))


def polarity(x, fs):
    """Reflectance PPG is inverted in raw counts: more blood means more
    absorption and fewer photons. Every textbook feature is defined on blood
    volume, so the signal is flipped before anything is measured."""
    d1 = savgol_filter(bandpass(x, fs), 21, 3, deriv=1, delta=1 / fs)
    return (-1.0 if float(skew(d1)) < 0 else 1.0)


def cancel(ir, red, fs, f0_guess=1.2):
    """alpha fitted only where the artifact lives and the pulse does not."""
    lo = max(0.15, 0.6 * f0_guess)
    hi = min(fs / 2 - 1, 4.5 * f0_guess)
    bs_b, bs_a = butter(4, [lo / (fs / 2), hi / (fs / 2)], btype="bandstop")
    wb_b, wb_a = butter(2, 0.15 / (fs / 2), "high")
    ir_a = filtfilt(bs_b, bs_a, filtfilt(wb_b, wb_a, ir))
    rd_a = filtfilt(bs_b, bs_a, filtfilt(wb_b, wb_a, red))
    den = float(rd_a @ rd_a)
    if den <= 0:
        return ir.copy(), 0.0
    alpha = float(ir_a @ rd_a) / den
    return ir - alpha * red, alpha


def corr(u, v):
    u, v = u - u.mean(), v - v.mean()
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    return float(u @ v) / (nu * nv) if nu and nv else 0.0


def ensemble(x_signed, fs):
    """Align beats on maximum dP/dt and stack. Window follows measured RR."""
    x = bandpass(x_signed, fs)
    d1 = savgol_filter(x, 21, 3, deriv=1, delta=1 / fs)
    sd = np.median(np.abs(x - np.median(x))) * 1.4826
    peaks, _ = find_peaks(x, distance=int(0.40 * fs), prominence=sd * 1.2)
    if len(peaks) < 5:
        return None

    rr = np.diff(peaks) / fs
    rr = rr[(rr > 0.4) & (rr < 1.6)]
    if len(rr) < 3:
        return None
    rr_med = float(np.median(rr))

    n_pre, n_post = int(0.30 * rr_med * fs), int(0.80 * rr_med * fs)

    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    bad = np.abs(x - med) > 5 * mad
    k = int(0.25 * fs)
    bad = np.convolve(bad.astype(float), np.ones(2 * k + 1), "same") > 0

    beats = []
    for p in peaks:
        lo = max(0, p - int(0.35 * fs))
        if p - lo < 10:
            continue
        up = lo + int(np.argmax(d1[lo:p]))
        s, e = up - n_pre, up + n_post
        if s < 0 or e > len(x) or bad[s:e].any():
            continue
        seg = x[s:e]
        beats.append(seg - seg[:n_pre].mean())

    if len(beats) < 4:
        return None

    B = np.array(beats)
    m = np.median(B, axis=0)
    keep = B[np.array([corr(z, m) for z in B]) > 0.80]
    if len(keep) < 3:
        keep, m2 = B, m
    else:
        m2 = np.median(keep, axis=0)
    r = float(np.median([corr(z, m2) for z in keep]))

    return dict(x=x, peaks=peaks, beats=B, keep=keep, avg=m2, r=r,
                n_pre=n_pre, rr=rr_med, bad=bad, rr_all=rr)


# ============================================================ feature extract
def extract(avg, n_pre, fs, rr_s):
    """Full PWA feature set from one ensemble-averaged beat.

    Everything is measured relative to the FOOT of the beat, not the
    alignment point, because the foot is where the pulse physically begins
    and is how every published definition is framed.
    """
    f = {}
    n = len(avg)
    t_ms = lambda i: 1000.0 * (i - foot) / fs

    # foot: minimum before the systolic peak
    search = min(n - 2, n_pre + int(0.45 * fs))
    sys_i = n_pre + int(np.argmax(avg[n_pre:search]))
    foot = int(np.argmin(avg[:sys_i])) if sys_i > 0 else 0

    base = float(avg[foot])
    amp = float(avg[sys_i] - base)
    if amp <= 0:
        return None
    f["pulse_amplitude"] = amp

    # --- timing ---------------------------------------------------------
    f["upstroke_ms"] = t_ms(sys_i)
    f["t_sys_peak_ms"] = t_ms(sys_i)

    trough = sys_i + int(np.argmin(avg[sys_i:])) if sys_i < n - 1 else sys_i
    f["decay_ms"] = 1000.0 * (trough - sys_i) / fs
    f["rise_decay_ratio"] = (f["upstroke_ms"] / f["decay_ms"]
                             if f["decay_ms"] > 0 else np.nan)

    # pulse width at fractions of amplitude -- measured across the whole beat
    for frac in (0.25, 0.50, 0.75):
        lvl = base + frac * amp
        above = np.where(avg >= lvl)[0]
        above = above[(above >= foot) & (above <= trough)]
        f[f"width_{int(frac*100)}_ms"] = (
            1000.0 * (above[-1] - above[0]) / fs if len(above) > 1 else np.nan)

    # --- APG ------------------------------------------------------------
    # Short window: the averaged beat is already denoised by sqrt(beats), and
    # a window wider than the a-wave smears the feature being measured.
    apg = savgol_filter(avg, 15, 3, deriv=2, delta=1 / fs)
    lo = max(0, n_pre - int(0.08 * fs))
    hi = min(n - 2, n_pre + int(0.12 * fs))
    ai = lo + int(np.argmax(apg[lo:hi])) if hi > lo else n_pre
    bi = ai + int(np.argmin(apg[ai:min(n, ai + int(0.10 * fs))]))
    ci = bi + int(np.argmax(apg[bi:min(n, bi + int(0.12 * fs))]))
    di = ci + int(np.argmin(apg[ci:min(n, ci + int(0.12 * fs))]))
    ei = di + int(np.argmax(apg[di:min(n, di + int(0.15 * fs))]))

    for nm, i in zip("abcde", (ai, bi, ci, di, ei)):
        f[f"apg_{nm}"] = float(apg[i])
        f[f"t_apg_{nm}_ms"] = t_ms(i)

    a = float(apg[ai])
    if a != 0:
        f["ba_ratio"] = float(apg[bi]) / a
        f["ca_ratio"] = float(apg[ci]) / a
        f["da_ratio"] = float(apg[di]) / a
        f["ea_ratio"] = float(apg[ei]) / a
        # Takazawa ageing index -- (b-c-d-e)/a, rises with arterial stiffness
        f["ageing_index"] = (float(apg[bi]) - float(apg[ci])
                             - float(apg[di]) - float(apg[ei])) / a
    else:
        for k in ("ba_ratio", "ca_ratio", "da_ratio", "ea_ratio", "ageing_index"):
            f[k] = np.nan

    # --- dicrotic notch and diastolic peak ------------------------------
    #
    # The notch is the e-wave of the APG, per Takazawa's nomenclature: a and
    # b are the systolic upstroke, c and d track the reflected wave, and e
    # marks the dicrotic notch. Taking the LARGEST positive APG deflection
    # in diastole instead picks the c-wave, which sits in the steep descent
    # well before the notch.
    ni = ei
    f["t_notch_ms"] = t_ms(ni)
    f["notch_height_ratio"] = float(avg[ni] - base) / amp

    # Diastolic peak: a genuine LOCAL maximum after the notch, found with
    # find_peaks. argmax is wrong here -- on a waveform still descending
    # through the window it returns the first sample, which silently reports
    # the notch itself as the diastolic peak and makes every downstream
    # ratio meaningless.
    #
    # Many peripheral waveforms have no distinct diastolic peak at all; a
    # damped shelf is not a peak. When there is none, these stay NaN rather
    # than being filled with a number that looks real.
    dhi = min(n - 2, ni + int(0.30 * fs))
    dp = None
    if dhi > ni + 4:
        seg = avg[ni:dhi]
        pk, props = find_peaks(seg, prominence=amp * 0.02)
        if len(pk):
            dp = ni + int(pk[int(np.argmax(props["prominences"]))])

    if dp is not None:
        f["t_dia_peak_ms"] = t_ms(dp)
        f["reflection_index"] = float(avg[dp] - base) / amp
        f["augmentation_index"] = float(avg[dp] - avg[sys_i]) / amp
        f["has_dia_peak"] = 1
    else:
        f["t_dia_peak_ms"] = np.nan
        f["reflection_index"] = np.nan
        f["augmentation_index"] = np.nan
        f["has_dia_peak"] = 0

    # Inflection point area ratio: area after the notch over area before.
    a1 = float(_trapz(avg[foot:ni] - base))
    a2 = float(_trapz(avg[ni:trough] - base))
    f["ipa_ratio"] = a2 / a1 if a1 > 0 else np.nan

    f["crest_time_ratio"] = f["upstroke_ms"] / (1000.0 * rr_s) if rr_s else np.nan
    return f


def harmonics_resolved(x_signed, fs, f0_hint, n):
    """Count harmonics contiguously from the fundamental.

    The fundamental is taken from the SPECTRUM, not from the beat detector.
    On a noisy capture the beat-interval estimate wanders by a few percent,
    and looking up the spectrum at 1.255 Hz when the true fundamental is
    1.333 Hz misses the peak completely -- every harmonic then reads as
    noise and a usable signal is scored zero. The hint only sets the search
    window.

    Counting is contiguous: a gap means the waveform shape is already
    broken, so a higher lucky spike past it does not count.
    """
    f, P = welch(bandpass(x_signed, fs), fs=fs, nperseg=min(8192, max(256, n // 2)))

    band = (f > max(0.6, f0_hint * 0.75)) & (f < min(f[-1], f0_hint * 1.35))
    f0 = float(f[band][np.argmax(P[band])]) if band.any() else f0_hint

    nres = 0
    for k in range(1, 9):
        fk = k * f0
        if fk > f[-1]:
            break
        # Take the local maximum within +/-5 %, not the nearest bin.
        #
        # Two things smear a harmonic across bins: spectral leakage, and
        # heart-rate variability, which frequency-modulates the k-th harmonic
        # by k times the RR variation. Nearest-bin lookup scores a clean
        # synthetic with five real harmonics as ZERO, so it is not a
        # conservative choice -- it is simply wrong.
        #
        # Validated against synthetics: no false positives on pure noise at
        # any width, accurate at 0 % HRV, and overcounting by about one at
        # high harmonics with 6 % HRV. That bias is acceptable for a quality
        # metric where the decision is "enough shape or not".
        w = (f > fk * 0.95) & (f < fk * 1.05)
        if not w.any():
            break
        peak = float(P[w].max())
        nb = (f > fk + 0.4) & (f < fk + 1.2)
        floor = float(P[nb].mean()) if nb.any() else 0.0
        if floor > 0 and peak / floor > 3:
            nres = k
        else:
            break
    return nres


def beat_template(avg, n_pre, fs, rr_s, n_points=48):
    """The ensemble beat as a fixed-length shape vector: from the foot to
    0.8 RR after it, amplitude scaled 0..1. Time is in fractions of the
    cardiac cycle so beats at different heart rates are comparable; the
    absolute timings are already separate features. 0.8 RR is the longest
    span every ensemble is guaranteed to contain."""
    n = len(avg)
    search = min(n - 2, n_pre + int(0.45 * fs))
    sys_i = n_pre + int(np.argmax(avg[n_pre:search]))
    foot = int(np.argmin(avg[:sys_i])) if sys_i > 0 else 0
    amp = float(avg[sys_i] - avg[foot])
    if amp <= 0:
        return None
    span = min(0.8 * rr_s * fs, n - 1 - foot)
    grid = foot + np.linspace(0.0, span, n_points)
    y = np.interp(grid, np.arange(n), avg)
    return (y - avg[foot]) / amp


def quality_gate(consistency, beats_kept, harmonics, artifact_pct,
                 clipped=0, drift_pct_per_min=0.0):
    """A single honest gate, so downstream code never has to re-litigate it.
    Harmonics are in here deliberately: this database exists to calibrate
    against waveform SHAPE, and with fewer than two contiguous harmonics the
    shape features are noise even when the beat detector is perfectly happy
    and consistency looks excellent.

    The same function gates the public training data, so the model is only
    ever trained on windows this device would itself have accepted."""
    d = drift_pct_per_min
    return bool(
        consistency >= 0.90
        and beats_kept >= 20
        and harmonics >= 2
        and artifact_pct < 20
        and clipped == 0
        and (not np.isfinite(d) or abs(d) < 8)
    )


def signal_features(sig, fs):
    """The device pipeline on one signal: polarity, ensemble, features,
    quality metrics. Raises CaptureError when there is no usable pulse.

    Returns (features, quality, ensemble_result)."""
    n = len(sig)
    sgn = polarity(sig, fs)
    res = ensemble(sgn * sig, fs)
    if res is None:
        raise CaptureError("no usable beats could be detected")
    feats = extract(res["avg"], res["n_pre"], fs, res["rr"])
    if feats is None:
        raise CaptureError("could not measure a pulse")
    f0 = 1.0 / res["rr"]
    rr_ms = res["rr_all"] * 1000.0
    q = {
        "polarity": sgn,
        "consistency": res["r"],
        "beats_kept": len(res["keep"]),
        "beats_total": len(res["beats"]),
        "harmonics": harmonics_resolved(sgn * sig, fs, f0, n),
        "artifact_pct": 100.0 * float(res["bad"].mean()),
        "hr_bpm": 60.0 * f0,
        "rr_ms": 1000.0 * res["rr"],
        "sdnn_ms": float(np.std(rr_ms)) if len(rr_ms) > 2 else np.nan,
        "rmssd_ms": float(np.sqrt(np.mean(np.diff(rr_ms) ** 2)))
                    if len(rr_ms) > 3 else np.nan,
    }
    return feats, q, res


# ============================================================ capture loading
class CaptureError(Exception):
    """A file that is not a usable capture. Raised rather than exiting, so a
    bulk import is never aborted by one bad file -- losing an entire batch
    because of a stray CSV in the folder is how you end up not bothering."""


def looks_like_capture(path):
    """Cheap check before doing any real work. Skips the database itself, its
    backups, and anything else that happens to be a CSV in the same folder."""
    base = os.path.basename(path).lower()
    if base.startswith("ppg_calibration"):
        return False
    try:
        with open(path, errors="ignore") as fh:
            head = [next(fh, "") for _ in range(40)]
    except OSError:
        return False
    for line in head:
        if line.startswith("#"):
            continue
        cols = [c.strip().lower() for c in line.split(",")]
        return ("raw" in cols) or ("red" in cols and "ir" in cols)
    return False


def load_capture(path):
    meta = {}
    with open(path) as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            m = re.match(r"#\s*([a-z_0-9]+):\s*(.*)", line)
            if m:
                meta[m.group(1)] = m.group(2).strip()
    df = pd.read_csv(path, comment="#")
    fs = float(meta.get("measured_fs_hz") or meta.get("nominal_fs_hz") or 400.0)

    if "red" in df.columns and "ir" in df.columns:
        return df["red"].to_numpy(float), df["ir"].to_numpy(float), fs, meta, "dual"
    if "raw" in df.columns:
        return None, df["raw"].to_numpy(float), fs, meta, "single"
    raise CaptureError("no 'red'/'ir' or 'raw' columns")


def choose_signal(red, ir, fs, kind, channel="auto"):
    """Which signal to analyse. Returns (signal, channel_name)."""
    if kind == "single":
        return ir, "raw"
    probe = ensemble(polarity(ir, fs) * ir, fs)
    resid, _ = cancel(ir, red, fs, 1.0 / probe["rr"] if probe else 1.2)
    if channel in ("ir", "red", "cancel"):
        return {"ir": ir, "red": red, "cancel": resid}[channel], channel
    # auto: pick whichever of ir / cancel gives the better consistency.
    # Cancellation helps when surface artifact dominates and actively hurts
    # when it does not, so this is decided per capture rather than assumed.
    best, chan_used, sig = -1.0, "ir", ir
    for lab, cand in (("ir", ir), ("cancel", resid)):
        r_ = ensemble(polarity(cand, fs) * cand, fs)
        if r_ and r_["r"] > best:
            best, chan_used, sig = r_["r"], lab, cand
    return sig, chan_used


# The start of a capture is dropped only while the signal is still settling
# (finger moving into the clip, contact pressure and blood volume under the
# sensor still changing) -- however long that is, often nothing. A fixed
# number of seconds can be forced with --skip-start.
SKIP_START_S = [None]            # None = find the unsettled start in the data
STEADY_DRIFT_PCT_MIN = 8.0       # the quality gate's drift limit
STEADY_SECONDS = 3               # steady seconds in a row that end the settling


def unsettled_seconds(ir, fs):
    """How many seconds at the start of a capture are still settling.

    The capture is cut into 1-s blocks. A block is steady when its pulse
    swing (2nd-98th percentile after removing the block's own trend) is
    between half and twice the capture's typical swing, and the DC level
    over the next 5 s drifts less than the quality gate's 8 %/min. Settling
    ends at the first of STEADY_SECONDS steady blocks in a row. Returns 0
    for a capture steady from the start, and 0 when no steady stretch is
    found at all (then nothing is cut and the per-reading quality gate
    decides)."""
    n1 = int(round(fs))
    nb = len(ir) // n1 if n1 > 0 else 0
    if nb < 8:
        return 0.0
    B = np.asarray(ir[:nb * n1], float).reshape(nb, n1)
    t = np.arange(n1)
    coef = np.polyfit(t, B.T, 1)
    det = B - (np.outer(coef[0], t) + coef[1][:, None])
    swing = np.percentile(det, 98, axis=1) - np.percentile(det, 2, axis=1)
    typical = float(np.median(swing[nb // 3:]))
    if not typical > 0:
        return 0.0
    dc = B.mean(axis=1)
    drift = np.full(nb, np.inf)
    for k in range(nb):
        seg = dc[k:k + 5]
        if len(seg) >= 3 and dc[k] > 0:
            drift[k] = 100.0 * np.polyfit(np.arange(len(seg)), seg, 1)[0] * 60.0 / dc[k]
    steady = (swing > 0.5 * typical) & (swing < 2.0 * typical) & \
        (np.abs(drift) < STEADY_DRIFT_PCT_MIN)
    for k in range(nb - STEADY_SECONDS + 1):
        if steady[k:k + STEADY_SECONDS].all():
            return float(k)
    return 0.0


def load_trimmed(path):
    """load_capture() minus the part of the start that is still settling.
    Everything that analyses a capture goes through here, so the rule cannot
    be applied in one place and forgotten in another."""
    red, ir, fs, meta, kind = load_capture(path)
    meta = dict(meta)
    try:
        already = float(meta.get("settle_discarded_s", 0) or 0)
    except ValueError:
        already = 0.0
    if SKIP_START_S[0] is not None:             # forced on the command line
        skip, how = float(SKIP_START_S[0]), "fixed"
    elif "settle_discarded_s" in meta:          # the Bluetooth clip already waited
        skip, how = 0.0, "clip"                 # for a steady signal before recording
    else:
        skip, how = unsettled_seconds(ir, fs), "auto"
    k = int(round(skip * fs))
    meta["_full_duration_s"] = len(ir) / fs
    meta["_skipped_s"] = min(skip, len(ir) / fs)
    meta["_trim_how"] = how
    meta["_settled_before_s"] = already
    ir = ir[k:]
    red = red[k:] if red is not None else None
    return red, ir, fs, meta, kind


def trim_text(meta):
    how, skip = meta.get("_trim_how"), meta.get("_skipped_s", 0)
    if how == "clip":
        return f"the clip waited {meta.get('_settled_before_s', 0):.0f} s for a steady signal"
    if how == "fixed":
        return f"first {skip:.0f} s dropped (--skip-start)"
    return (f"first {skip:.0f} s still settling, dropped" if skip > 0
            else "steady from the start, nothing dropped")


def _device_clipped(meta):
    """Clipped 400 Hz samples counted on the clip. Its 100 Hz readings are
    filtered, so saturation no longer shows as values at full scale."""
    try:
        return int(float(meta.get("device_clipped", 0) or 0))
    except ValueError:
        return 0


def analyse_capture(path, channel="auto"):
    """Returns a dict matching SCHEMA, or raises CaptureError with a reason."""
    red, ir, fs, meta, kind = load_trimmed(path)
    n = len(ir)
    if n < 10 * fs:
        raise CaptureError(
            f"only {n/fs:.1f} s of steady data ({trim_text(meta)}) -- need at least "
            f"10 s for a stable ensemble")

    sig, chan_used = choose_signal(red, ir, fs, kind, channel)

    feats, q, res = signal_features(sig, fs)

    dc = float(ir.mean())
    t = np.arange(n) / fs
    drift = float(np.polyfit(t, ir, 1)[0])

    row = dict.fromkeys(SCHEMA, np.nan)
    row.update(feats)
    row.update({
        "capture_id": os.path.splitext(os.path.basename(path))[0],
        "added_at": datetime.now().isoformat(timespec="seconds"),
        "recorded_at": meta.get("recorded_at", ""),
        "source_file": os.path.abspath(path),
        "site": meta.get("site", ""),
        "channel": chan_used,
        "board_fw": meta.get("board_fw", ""),
        "recorder": meta.get("recorder", ""),
        "settle_drift": meta.get("settle_drift_counts_per_s", ""),
        "notes": meta.get("notes", ""),
        "cuff_sbp": float(meta["cuff_sbp_mmhg"]) if "cuff_sbp_mmhg" in meta else np.nan,
        "cuff_dbp": float(meta["cuff_dbp_mmhg"]) if "cuff_dbp_mmhg" in meta else np.nan,
        "cuff_map": float(meta["cuff_map_mmhg"]) if "cuff_map_mmhg" in meta else np.nan,
        "cuff_hr": float(meta["cuff_hr_bpm"]) if "cuff_hr_bpm" in meta else np.nan,
        "consistency": q["consistency"],
        "beats_kept": q["beats_kept"],
        "beats_total": q["beats_total"],
        "harmonics": q["harmonics"],
        "artifact_pct": q["artifact_pct"],
        "drift_pct_per_min": 100.0 * drift * 60.0 / dc if dc else np.nan,
        "clipped": max(int((ir >= FULL_SCALE).sum()), _device_clipped(meta)),
        "fs_hz": fs,
        "duration_s": n / fs,
        "dc_mean": dc,
        "dc_pct_fs": 100.0 * dc / FULL_SCALE,
        "perfusion_index": 100.0 * feats["pulse_amplitude"] / dc if dc else np.nan,
        "hr_bpm": q["hr_bpm"],
        "rr_ms": q["rr_ms"],
        "sdnn_ms": q["sdnn_ms"],
        "rmssd_ms": q["rmssd_ms"],
    })

    row["quality_ok"] = quality_gate(
        row["consistency"], row["beats_kept"], row["harmonics"],
        row["artifact_pct"], row["clipped"],
        row["drift_pct_per_min"] if np.isfinite(row["drift_pct_per_min"]) else 99.0)
    return row


# ============================================================ database layer
def db_path(args):
    """Default the database to sit beside the capture files, so it ends up
    in the same folder you already keep recordings in rather than wherever
    the terminal happened to be."""
    if args.db:
        return os.path.abspath(args.db)
    csv = getattr(args, "csv", None)
    if isinstance(csv, (list, tuple)):
        csv = csv[0] if csv else None
    base = os.path.dirname(os.path.abspath(csv)) if csv else os.getcwd()
    if not os.path.isdir(base):
        base = os.getcwd()
    return os.path.join(base, DB_NAME)


# Columns that hold text. An all-NaN column is inferred as float64 by pandas,
# and writing a string into it then fails -- which is exactly what happens the
# first time you set a condition on a database that has none yet.
TEXT_COLS = ["capture_id", "added_at", "recorded_at", "source_file", "site",
             "channel", "board_fw", "recorder", "settle_drift", "notes",
             "condition"]


def db_load(path):
    if not os.path.exists(path):
        df = pd.DataFrame(columns=SCHEMA)
    else:
        df = pd.read_csv(path)
        for c in SCHEMA:                  # tolerate an older schema
            if c not in df.columns:
                df[c] = np.nan
        df = df[SCHEMA]
    for c in TEXT_COLS:
        df[c] = df[c].astype(object)
    return df


def db_save(df, path):
    """Atomic, with a backup of what was there before.

    Writing straight over the file means an interrupted write -- a closed
    laptop, a full disk -- leaves a half-written database and the cuff
    readings in it are not recoverable. Temp file plus rename cannot.
    """
    if os.path.exists(path):
        shutil.copy2(path, path.replace(".csv", ".bak.csv"))
    d = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    os.close(fd)
    try:
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        # os.replace already consumed tmp on success; this only fires when
        # the write was interrupted, so the folder is not littered with
        # half-written temp files after a crash.
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


# ============================================================ commands
def cmd_add(args):
    path = db_path(args)
    df = db_load(path)
    added, skipped, failed = 0, 0, 0

    for csv in args.csv:
        if not os.path.exists(csv):
            print(f"  missing  {csv}")
            failed += 1
            continue
        if not looks_like_capture(csv):
            print(f"  not a capture, skipping: {os.path.basename(csv)}")
            continue
        try:
            row = analyse_capture(csv, args.channel)
        except Exception as e:
            # Deliberately broad. A truncated or malformed file fails deep
            # inside scipy with a ValueError, not with anything this module
            # raises, and losing a whole bulk import to one stray file is the
            # worst possible outcome here.
            kind = "" if isinstance(e, CaptureError) else f"{type(e).__name__}: "
            print(f"  FAILED   {os.path.basename(csv)}: {kind}{e}")
            failed += 1
            continue

        if row["capture_id"] in set(df["capture_id"].astype(str)):
            if not args.force:
                print(f"  skip   {row['capture_id']}  (already in database, "
                      f"use --force to replace)")
                skipped += 1
                continue
            df = df[df["capture_id"].astype(str) != row["capture_id"]]

        for k, v in (("cuff_sbp", args.sbp), ("cuff_dbp", args.dbp),
                     ("cuff_map", args.map), ("condition", args.condition)):
            if v is not None:
                row[k] = v

        df = pd.concat([df, pd.DataFrame([row])[SCHEMA]], ignore_index=True)
        added += 1

        q = "ok " if row["quality_ok"] else "POOR"
        cuff = (f"{row['cuff_sbp']:.0f}/{row['cuff_dbp']:.0f}"
                if np.isfinite(row["cuff_sbp"]) else "no cuff")
        print(f"  added  {row['capture_id']}")
        print(f"         {q}  r={row['consistency']:.3f}  "
              f"beats={row['beats_kept']}/{row['beats_total']}  "
              f"harm={row['harmonics']}  PI={row['perfusion_index']:.3f}%  "
              f"ch={row['channel']}")
        ri = (f"RI {row['reflection_index']:.3f}"
              if np.isfinite(row["reflection_index"])
              else f"notch {row['notch_height_ratio']:.3f} (no dia peak)")
        print(f"         cuff {cuff}   HR {row['hr_bpm']:.0f}   "
              f"b/a {row['ba_ratio']:+.3f}   {ri}")
        if not row["quality_ok"]:
            why = []
            if row["consistency"] < 0.90: why.append(f"r={row['consistency']:.2f}")
            if row["beats_kept"] < 20: why.append(f"only {row['beats_kept']} beats")
            if row["harmonics"] < 2:
                why.append(f"{row['harmonics']} harmonics (shape is noise)")
            if row["artifact_pct"] >= 20: why.append(f"{row['artifact_pct']:.0f}% artifact")
            if row["clipped"]: why.append(f"{row['clipped']} clipped")
            if abs(row["drift_pct_per_min"]) >= 8:
                why.append(f"drift {row['drift_pct_per_min']:+.1f}%/min")
            print(f"         flagged: {', '.join(why)}")

    db_save(df, path)
    tail = f", {failed} failed" if failed else ""
    print(f"\n  {added} added, {skipped} skipped{tail} -> {path}")
    _readiness(df)


def _readiness(df):
    usable = df[(df["quality_ok"] == True) & df["cuff_sbp"].notna()]
    print(f"\n  database: {len(df)} captures, {len(usable)} usable with a cuff reading")
    if len(usable) >= 2:
        rng = usable["cuff_sbp"].max() - usable["cuff_sbp"].min()
        print(f"  systolic range covered: {usable['cuff_sbp'].min():.0f} to "
              f"{usable['cuff_sbp'].max():.0f} mmHg  (spread {rng:.0f})")
        if len(usable) < 3:
            print("  need at least 3 for a two-parameter fit")
        elif rng < 15:
            print("  !! spread is too small to fit a slope. Add a capture under")
            print("     a pressor stimulus -- sustained isometric effort, or a")
            print("     cold pressor -- to push systolic 20 mmHg or more.")
        else:
            print("  ready to fit")
    else:
        print("  need at least 3 usable captures with cuff readings to fit")


def cmd_scan(args):
    """Walk a folder and import every capture found.

    For bringing in recordings made before this database existed. Captures
    without a cuff reading are still worth storing -- they carry signal
    quality, placement and firmware history, and 'set' can attach a reading
    later if you wrote one down elsewhere.
    """
    root = os.path.abspath(args.folder)
    if not os.path.isdir(root):
        sys.exit(f"not a folder: {root}")

    found = []
    for dirpath, _, names in os.walk(root):
        for nm in sorted(names):
            if nm.lower().endswith(".csv"):
                full = os.path.join(dirpath, nm)
                if looks_like_capture(full):
                    found.append(full)
        if not args.recursive:
            break

    if not found:
        print(f"  no captures found under {root}")
        return
    print(f"  found {len(found)} capture file(s) under {root}\n")

    args.csv = found
    args.condition = args.condition
    args.sbp = args.dbp = args.map = None
    cmd_add(args)


def cmd_set(args):
    """Attach or correct a cuff reading on a capture already in the database.

    Most recordings made before the cuff arrived have no reference in their
    header. If you noted the readings on paper or in a phone, this is how
    they get in without re-recording anything.
    """
    path = db_path(args)
    df = db_load(path)
    if df.empty:
        sys.exit(f"empty database at {path}")

    ids = df["capture_id"].astype(str)
    hits = ids[ids.str.contains(args.capture_id, regex=False, na=False)]
    if hits.empty:
        print(f"  no capture matching '{args.capture_id}'. Known ids:")
        for i in ids:
            print(f"    {i}")
        sys.exit(1)
    if len(hits) > 1:
        print(f"  '{args.capture_id}' matches {len(hits)} captures:")
        for i in hits:
            print(f"    {i}")
        sys.exit("  be more specific")

    idx = hits.index[0]
    changes = []
    for key, val in (("cuff_sbp", args.sbp), ("cuff_dbp", args.dbp),
                     ("cuff_map", args.map), ("cuff_hr", args.cuff_hr),
                     ("condition", args.condition), ("notes", args.notes)):
        if val is not None:
            old = df.at[idx, key]
            df.at[idx, key] = val
            changes.append(f"{key}: {old} -> {val}")

    if not changes:
        sys.exit("  nothing to set -- pass --sbp / --dbp / --condition / --notes")

    db_save(df, path)
    print(f"  {df.at[idx, 'capture_id']}")
    for c in changes:
        print(f"    {c}")
    _readiness(df)


def cmd_list(args):
    path = db_path(args)
    df = db_load(path)
    if df.empty:
        print(f"empty database at {path}")
        return
    cols = ["capture_id", "site", "channel", "cuff_sbp", "cuff_dbp",
            "condition", "quality_ok", "consistency", "beats_kept",
            "harmonics", "perfusion_index", "hr_bpm", "ba_ratio"]
    view = df[cols].copy()
    view["capture_id"] = view["capture_id"].astype(str).str.slice(0, 30)
    with pd.option_context("display.width", 200, "display.max_columns", 50,
                           "display.float_format", lambda v: f"{v:.3f}"):
        print(view.to_string(index=False))
    _readiness(df)


def cmd_rebuild(args):
    """Recompute every row from its source CSV, preserving cuff readings."""
    path = db_path(args)
    df = db_load(path)
    if df.empty:
        print("nothing to rebuild")
        return
    rows = []
    for _, old in df.iterrows():
        src = old["source_file"]
        if not isinstance(src, str) or not os.path.exists(src):
            print(f"  missing  {old['capture_id']}  ({src}) -- keeping old row")
            rows.append(old.to_dict())
            continue
        try:
            new = analyse_capture(src, args.channel)
        except CaptureError as e:
            print(f"  failed   {old['capture_id']}: {e}")
            rows.append(old.to_dict())
            continue
        # the cuff reading and condition are the irreplaceable part
        for k in ("cuff_sbp", "cuff_dbp", "cuff_map", "cuff_hr", "condition"):
            if pd.notna(old.get(k)) and str(old.get(k)) != "":
                new[k] = old[k]
        rows.append(new)
        print(f"  rebuilt  {old['capture_id']}")
    db_save(pd.DataFrame(rows)[SCHEMA], path)
    print(f"\n  rebuilt {len(rows)} rows -> {path}")


def cmd_fit(args):
    path = db_path(args)
    df = db_load(path)
    usable = df[(df["quality_ok"] == True) & df["cuff_sbp"].notna()].copy()

    print(f"  {len(usable)} usable captures with cuff readings\n")
    if len(usable) < 3:
        print("  Not enough to fit. Three is the practical minimum for a")
        print("  two-parameter model, and they must span a real pressure")
        print("  range -- a single resting reading fixes an offset and tells")
        print("  you nothing about slope.")
        return

    rng = usable["cuff_sbp"].max() - usable["cuff_sbp"].min()
    if rng < 15:
        print(f"  !! systolic spread is only {rng:.0f} mmHg. Any slope fitted")
        print("     across that is noise. Collect a capture under a pressor")
        print("     stimulus first.")
        if not args.force:
            return

    # Candidate single features. With a handful of points, a one-feature
    # model is the only honest choice: fitting more coefficients than you
    # have points reproduces the training data perfectly and predicts
    # nothing.
    cands = ["ba_ratio", "reflection_index", "augmentation_index",
             "upstroke_ms", "t_notch_ms", "width_50_ms", "ipa_ratio",
             "ageing_index", "crest_time_ratio", "hr_bpm",
             "notch_height_ratio", "da_ratio", "width_25_ms", "rise_decay_ratio"]
    cands = [c for c in cands if c in usable and usable[c].notna().sum() >= 3]

    # Heart rate is the headline confound in this whole field. Waveform shape
    # depends on heart rate independently of pressure, and anything that
    # raises pressure -- exercise, isometric effort, stress -- raises heart
    # rate too. A model can score beautifully by reading heart rate and
    # calling it blood pressure, then fail completely on anyone whose
    # pressure moves without their pulse following.
    #
    # So every feature also gets a PARTIAL correlation, holding heart rate
    # fixed. A feature whose plain r is strong but whose partial r collapses
    # is tracking your pulse, not your pressure.
    def partial_r(x, y, z):
        rxy = float(np.corrcoef(x, y)[0, 1])
        rxz = float(np.corrcoef(x, z)[0, 1])
        ryz = float(np.corrcoef(y, z)[0, 1])
        den = np.sqrt(max(1e-12, (1 - rxz ** 2) * (1 - ryz ** 2)))
        return (rxy - rxz * ryz) / den

    print(f"  {'feature':<22} {'target':>6} {'r':>7} {'r|HR':>7} "
          f"{'slope':>10} {'resid sd':>9}")
    results = []
    for target in ("cuff_sbp", "cuff_dbp"):
        for c in cands:
            # dedupe: when the feature IS hr_bpm the column would repeat,
            # and sub[c] then returns a DataFrame rather than a Series
            cols = list(dict.fromkeys([c, target, "hr_bpm"]))
            sub = usable[cols].dropna()
            if len(sub) < 3 or sub[c].std() == 0:
                continue
            x, y = sub[c].to_numpy(), sub[target].to_numpy()
            z = sub["hr_bpm"].to_numpy()
            r = float(np.corrcoef(x, y)[0, 1])
            pr = (partial_r(x, y, z) if len(sub) >= 4 and z.std() > 0
                  else float("nan"))
            slope, icpt = np.polyfit(x, y, 1)
            resid = float(np.std(y - (slope * x + icpt)))
            results.append((target, c, r, slope, icpt, resid, len(sub), pr))
            prt = f"{pr:+7.3f}" if np.isfinite(pr) else "      -"
            tag = "  <- HR itself" if c == "hr_bpm" else ""
            print(f"  {c:<22} {target[-3:]:>6} {r:+7.3f} {prt} {slope:10.3f} "
                  f"{resid:9.1f}{tag}")

    hr_r = {t: abs(r) for t, c, r, *_ in results if c == "hr_bpm"}
    if hr_r and max(hr_r.values()) > 0.8:
        print(f"\n  !! heart rate alone correlates at r={max(hr_r.values()):.3f}.")
        print("     Your pressure and your pulse moved together across these")
        print("     captures, so NOTHING here can be separated from heart rate.")
        print("     Add a capture where one moves without the other: sustained")
        print("     isometric effort raises pressure with comparatively little")
        print("     heart rate change, which is exactly why it is the standard")
        print("     pressor test.")

    print("\n  CAUTION")
    print("  With this few points, the best-correlating feature is partly the")
    print("  luckiest one. Correlation across 3 to 5 captures is not evidence")
    print("  that a feature tracks pressure -- it is a starting hypothesis to")
    print("  test against captures the fit has never seen.")
    print("  The honest baseline to beat is predicting your own mean every")
    print("  time; compute it below.")

    for target in ("cuff_sbp", "cuff_dbp"):
        y = usable[target].dropna().to_numpy()
        if len(y) >= 2:
            print(f"    {target}: mean {y.mean():.1f}, sd {y.std():.1f} mmHg "
                  f"<- a model must beat this sd to be worth anything")

    if args.save and results:
        best = {}
        for target in ("cuff_sbp", "cuff_dbp"):
            # Rank by partial correlation where it exists, and never save
            # heart rate itself as the model -- that is a pulse meter with a
            # blood pressure label on it.
            rs = [r for r in results if r[0] == target and r[1] != "hr_bpm"]
            if not rs:
                continue
            def score(r):
                return abs(r[7]) if np.isfinite(r[7]) else abs(r[2])
            b = max(rs, key=score)
            best[target] = dict(feature=b[1], r=b[2], partial_r_given_hr=b[7],
                                slope=b[3], intercept=b[4], resid_sd=b[5],
                                n=b[6])
        out = path.replace(".csv", "_model.json")
        with open(out, "w") as fh:
            json.dump({"fitted_at": datetime.now().isoformat(timespec="seconds"),
                       "n_captures": len(usable), "models": best}, fh, indent=2)
        print(f"\n  saved {out}")


def cmd_predict(args):
    path = db_path(args)
    model_path = path.replace(".csv", "_model.json")
    if not os.path.exists(model_path):
        sys.exit(f"no model at {model_path} -- run 'fit --save' first")
    with open(model_path) as fh:
        model = json.load(fh)

    row = analyse_capture(args.csv[0], args.channel)
    print(f"  {row['capture_id']}   r={row['consistency']:.3f}  "
          f"{'ok' if row['quality_ok'] else 'POOR QUALITY'}")
    for target, m in model["models"].items():
        v = row.get(m["feature"], np.nan)
        if not np.isfinite(v):
            print(f"  {target}: feature {m['feature']} unavailable")
            continue
        pred = m["slope"] * v + m["intercept"]
        print(f"  {target}: {pred:.0f} mmHg   "
              f"(from {m['feature']}={v:.3f}, fit sd {m['resid_sd']:.1f}, "
              f"n={m['n']})")
    print("\n  These are estimates from a model fitted on a handful of points.")
    print("  Check against a cuff before believing any of them.")


# ============================================================ ML model (VitalDB-trained)
PROFILE_NAME = "ppg_profile.json"


def profile_path(args):
    return os.path.join(os.path.dirname(db_path(args)), PROFILE_NAME)


def cmd_profile(args):
    """Who is wearing the sensor. The population model uses age, sex, height
    and weight -- they explain a real share of between-person BP differences
    -- so they are entered once, like at the initial calibration."""
    path = profile_path(args)
    prof = {}
    if os.path.exists(path):
        with open(path) as fh:
            prof = json.load(fh)
    for k in ("age", "sex", "height_cm", "weight_kg", "skin_tone", "calib"):
        v = getattr(args, k, None)
        if v is not None:
            prof[k] = v
    if any(getattr(args, k, None) is not None for k in
           ("age", "sex", "height_cm", "weight_kg", "skin_tone", "calib")):
        with open(path, "w") as fh:
            json.dump(prof, fh, indent=2)
        print(f"  saved {path}")
    for k, v in prof.items():
        print(f"    {k:10s} {v}")
    if not prof:
        print("  no profile yet: profile --age 23 --sex M --height 175 --weight 70")


def windows_from_arrays(red, ir, fs, kind, channel, win_s, device_clipped=0,
                        height_cm=None, skip_s=0.0):
    """Cut a recording into consecutive device readings (win_s each) and
    analyse every one exactly as the device would. Shared by the laptop
    (_windows, from a file) and the phone app (from a Bluetooth reading), so
    both take the identical path. Returns (windows, channel used)."""
    import ppg_model as pm
    if height_cm is None:
        height_cm = _PROFILE_HEIGHT[0]
    n = int(win_s * fs)
    if len(ir) < n:
        return [], "-"
    sig, chan = choose_signal(red, ir, fs, kind, channel)
    out = []
    for k, s0 in enumerate(range(0, len(sig) - n + 1, n)):
        raw = ir[s0:s0 + n]
        dc = float(raw.mean())
        t = np.arange(n) / fs
        drift = 100.0 * float(np.polyfit(t, raw, 1)[0]) * 60.0 / dc if dc else np.nan
        w = pm.analyse_window(sig[s0:s0 + n], fs,
                              clipped=max(int((raw >= FULL_SCALE).sum()), device_clipped),
                              drift_pct_per_min=drift,
                              height_cm=height_cm)
        w["t0"] = skip_s + s0 / fs         # seconds from the start of the file
        out.append(w)
    return out, chan


def _windows(path, channel, win_s):
    """Cut a capture file into consecutive device readings (win_s each)."""
    red, ir, fs, meta, kind = load_trimmed(path)
    if len(ir) < int(win_s * fs):
        return [], "-", meta          # too short once the unsettled start is dropped
    out, chan = windows_from_arrays(red, ir, fs, kind, channel, win_s,
                                    _device_clipped(meta), _PROFILE_HEIGHT[0],
                                    meta["_skipped_s"])
    return out, chan, meta


def _too_short_text(meta):
    full, skip = meta.get("_full_duration_s", 0), meta.get("_skipped_s", 0)
    if skip > 0:
        return (f"too short: {full:.0f} s, of which the first {skip:.0f} s were still "
                f"settling -- a reading needs 30 steady seconds")
    return f"too short: {full:.0f} s -- a reading needs at least 30 s"


_PROFILE_HEIGHT = [np.nan]


def _capture_minutes(recorded_at, name=""):
    """When a capture was recorded, in minutes on a common clock: the
    recorder's 'recorded_at' header, else a YYYYMMDD_HHMMSS stamp in the file
    name. None if neither is there (time-weighting then falls back to equal
    weights)."""
    stamp = None
    if isinstance(recorded_at, str) and recorded_at.strip():
        try:
            stamp = datetime.fromisoformat(recorded_at.strip())
        except ValueError:
            stamp = None
    if stamp is None:
        m = re.search(r"(20\d{6})_(\d{6})", str(name))
        if m:
            try:
                stamp = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
            except ValueError:
                stamp = None
    if stamp is None:
        return None
    if stamp.tzinfo is not None:
        stamp = stamp.replace(tzinfo=None)
    return (stamp - datetime(2000, 1, 1)).total_seconds() / 60.0



# ============================================================ personal calibration
PERSONAL_NAME = "ppg_personal.json"
PERSONAL_FORMAT = "ppg-personal/1"


def _read_meta(path):
    """Just the '# key: value' header of a capture (no data)."""
    meta = {}
    with open(path, errors="ignore") as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            m = re.match(r"#\s*([a-z_0-9]+):\s*(.*)", line)
            if m:
                meta[m.group(1)] = m.group(2).strip()
    return meta


def _base_id(name):
    """Capture id without a copy/upload prefix like '99989c91-', so the same
    recording is recognised under either name."""
    return re.sub(r"^[0-9a-f]{8}-", "", str(name))


def _find_first(cands):
    for c in cands:
        if c and os.path.exists(c):
            return c
    return None


def _load_model(args):
    import ppg_model as pm
    model_path = _find_first([args.model,
                              os.path.join(os.path.dirname(db_path(args)), "ppg_bp_model.json"),
                              "ppg_bp_model.json"])
    if not model_path:
        sys.exit("no ppg_bp_model.json here or beside the captures -- pass --model")
    model = pm.BPModel(model_path)
    info = model.m.get("trained_on", {})
    if model.m.get("label"):
        print(f"  !! model label: {model.m['label']}")
    print(f"  model: {os.path.basename(model_path)}  "
          f"({info.get('subjects', '?')} subjects, {info.get('windows', '?')} windows, "
          f"labels from {info.get('label_source', '?')})")
    return model, model_path


def _load_profile(args, model_path=None):
    """age/sex/height/weight: beside the database, else in this folder, else
    beside the model."""
    pp = _find_first([profile_path(args), PROFILE_NAME,
                      os.path.join(os.path.dirname(os.path.abspath(model_path)), PROFILE_NAME)
                      if model_path else None])
    prof = {}
    if pp:
        with open(pp) as fh:
            prof = json.load(fh)
    else:
        print("  (no profile -- age/sex/height/weight unknown; the population "
              "model is worse without them. See 'profile'.)")
    _PROFILE_HEIGHT[0] = float(prof.get("height_cm", np.nan) or np.nan)
    demo = {k: prof.get(k) for k in ("age", "sex", "height_cm", "weight_kg")}
    return prof, demo


def _capture_files(items, recursive=False):
    """Files, folders or wildcard patterns (Windows does not expand *.csv for
    Python) -> capture files, in order, without duplicates."""
    import glob
    out = []
    for it in items:
        if os.path.isdir(it):
            for dirpath, _, names in os.walk(it):
                out += [os.path.join(dirpath, n) for n in sorted(names) if n.lower().endswith(".csv")]
                if not recursive:
                    break
        elif any(ch in it for ch in "*?["):
            out += sorted(glob.glob(it))
        else:
            out.append(it)
    seen, res = set(), []
    for f in out:
        a = os.path.abspath(f)
        if a in seen:
            continue
        seen.add(a)
        if not os.path.exists(f):
            print(f"  missing: {f}")
        elif looks_like_capture(f):
            res.append(f)
    return res


def _labels_table(folder, path=None):
    """Optional labels file for captures whose header has no cuff reading:
    a CSV with a file-name column and sbp, dbp (optional map, condition)."""
    path = path or _find_first([os.path.join(folder, n) for n in
                                ("labels.csv", "cuff_labels.csv", "labels.xlsx")])
    if not path:
        return {}, None
    df = pd.read_excel(path) if path.lower().endswith(".xlsx") else pd.read_csv(path)
    cols = {c.strip().lower(): c for c in df.columns}
    pick = lambda *names: next((cols[n] for n in names if n in cols), None)
    cf, cs, cd = pick("file", "filename", "capture", "capture_id", "name"), \
        pick("sbp", "cuff_sbp", "systolic", "cuff_sbp_mmhg"), \
        pick("dbp", "cuff_dbp", "diastolic", "cuff_dbp_mmhg")
    cm, cc = pick("map", "cuff_map", "cuff_map_mmhg"), pick("condition", "notes")
    if not (cf and cs and cd):
        sys.exit(f"{path}: need columns file, sbp, dbp (found {list(df.columns)})")
    out = {}
    for _, r in df.iterrows():
        key = os.path.splitext(os.path.basename(str(r[cf]).strip()))[0].lower()
        try:
            bp = {"sbp": float(r[cs]), "dbp": float(r[cd])}
        except (TypeError, ValueError):
            continue
        if cm and pd.notna(r[cm]):
            bp["map"] = float(r[cm])
        out[key] = {"bp": bp, "condition": str(r[cc]) if cc and pd.notna(r[cc]) else ""}
    return out, path


def _cuff_for(path, meta, labels):
    """Cuff reading for a capture: its own header first, then the labels file
    (matched on the file name, or on the name with a leading id- removed)."""
    import ppg_model as pm
    bp, cond, src = None, meta.get("condition", ""), None
    try:
        if "cuff_sbp_mmhg" in meta and "cuff_dbp_mmhg" in meta:
            bp = {"sbp": float(meta["cuff_sbp_mmhg"]), "dbp": float(meta["cuff_dbp_mmhg"])}
            if meta.get("cuff_map_mmhg"):
                bp["map"] = float(meta["cuff_map_mmhg"])
            src = "header"
    except ValueError:
        bp = None
    if bp is None and labels:
        stem = os.path.splitext(os.path.basename(path))[0].lower()
        hit = labels.get(stem) or labels.get(stem.split("-", 1)[-1])
        if hit:
            bp, cond, src = dict(hit["bp"]), hit["condition"] or cond, "labels file"
    if bp is None or not (np.isfinite(bp["sbp"]) and np.isfinite(bp["dbp"])):
        return None, cond, None
    if not np.isfinite(bp.get("map", np.nan)):
        bp["map"] = pm.map_from(bp["sbp"], bp["dbp"])
        src += ", MAP = DBP + PP/3"
    return bp, cond, src


def _median_window(good):
    """One calibration window from all the good 30-s windows of a capture:
    the median of every shape feature and of the beat template. Less noisy
    than any single window, and the cuff reading belongs to the whole
    capture anyway."""
    import ppg_model as pm
    F = np.array([pm.shape_vector(w["feats"]) for w in good])
    T = np.array([w["template"] for w in good])
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            f = np.nanmedian(F, axis=0)
    return {"feats": dict(zip(pm.SHAPE_FEATURES, f.tolist())),
            "template": np.median(T, axis=0), "ok": True, "reason": None,
            "t0": float(np.median([w["t0"] for w in good])), "quality": {}}


def _capture_anchor(path, channel, bp, cond=""):
    """A labelled capture -> calibration anchor (or None, reason)."""
    import ppg_model as pm
    ws, chan, meta = _windows(path, channel, pm.WIN_S)
    good = [w for w in ws if w["ok"]]
    stem = os.path.splitext(os.path.basename(path))[0]
    if not ws:
        return None, _too_short_text(meta), ws, meta
    if not good:
        why = sorted({w["reason"] for w in ws if w["reason"]})
        return None, ("no 30 s window passes the quality gate" +
                      (f" ({', '.join(why)})" if why else "")), ws, meta
    t_min = _capture_minutes(meta.get("recorded_at"), stem)
    w = _median_window(good)
    return {"w": w, "bp": bp, "id": stem, "file": os.path.abspath(path),
            "site": meta.get("site", ""), "condition": cond or "",
            "recorded_at": meta.get("recorded_at", ""),
            "t": None if t_min is None else t_min + w["t0"] / 60.0,
            "n_good": len(good), "n_windows": len(ws), "channel": chan}, None, ws, meta


def _save_personal(path, anchors, model_path, summary):
    import ppg_model as pm
    data = {"format": PERSONAL_FORMAT, "feature_version": pm.FEATURE_VERSION,
            "signal_path": pm.SIGNAL_PATH,
            "created": datetime.now().isoformat(timespec="seconds"),
            "model": os.path.basename(model_path), "summary": summary,
            "anchors": [{"id": a["id"], "file": a["file"], "site": a["site"],
                         "condition": a["condition"], "recorded_at": a["recorded_at"],
                         "t": a["t"], "bp": a["bp"], "n_good": a["n_good"],
                         "feats": {k: (None if not np.isfinite(v) else float(v))
                                   for k, v in a["w"]["feats"].items()},
                         "template": [float(x) for x in a["w"]["template"]]}
                        for a in anchors]}
    with open(path, "w") as fh:
        json.dump(data, fh, indent=1)


def _load_personal(path):
    import ppg_model as pm
    with open(path) as fh:
        d = json.load(fh)
    if d.get("format") != PERSONAL_FORMAT:
        sys.exit(f"{path} is not a personal calibration file")
    if d.get("feature_version") != pm.FEATURE_VERSION:
        sys.exit(f"{path} was made with features '{d.get('feature_version')}', these "
                 f"scripts use '{pm.FEATURE_VERSION}' -- run personalize again")
    if d.get("signal_path") != pm.SIGNAL_PATH:
        sys.exit(f"{path} was made with an older signal path; the calibration readings "
                 f"must be re-analysed the way new readings are. Run (takes seconds):\n"
                 f"    py -3 ppg_calib.py personalize ind_data_train --save")
    out = []
    for a in d["anchors"]:
        feats = {k: (np.nan if v is None else v) for k, v in a["feats"].items()}
        out.append({"w": {"feats": feats, "template": np.array(a["template"], float),
                          "ok": True, "reason": None, "t0": 0.0, "quality": {}},
                    "bp": a["bp"], "id": a["id"], "file": a.get("file", ""),
                    "site": a.get("site", ""), "condition": a.get("condition", ""),
                    "t": a.get("t"), "n_good": a.get("n_good")})
    return out, d


def cmd_personalize(args):
    """Calibrate the VitalDB model to YOUR waveforms with every labelled
    capture in a folder, and test that honestly: each labelled capture is
    predicted from all the OTHERS (leave-one-capture-out) and compared with
    its own cuff reading, next to the baselines it has to beat."""
    import ppg_model as pm
    folder = os.path.abspath(args.folder)
    if not os.path.isdir(folder):
        sys.exit(f"not a folder: {folder}")
    files = _capture_files([folder], args.recursive)
    args.csv = files
    model, model_path = _load_model(args)
    prof, demo = _load_profile(args, model_path)
    labels, lab_path = _labels_table(folder, args.labels)
    print(f"  folder: {folder}\n  {len(files)} capture file(s)" +
          (f"; labels file: {os.path.basename(lab_path)}" if lab_path else
           "; cuff readings taken from each file's header"))

    anchors, rows = [], []
    for f in files:
        try:
            meta = _read_meta(f)
        except Exception as e:
            print(f"  FAILED {os.path.basename(f)}: {e}")
            continue
        bp, cond, src = _cuff_for(f, meta, labels)
        stem = os.path.splitext(os.path.basename(f))[0]
        site = meta.get("site", "")
        row = {"id": stem, "site": site, "cuff": bp, "source": src, "status": ""}
        if bp is None:
            row["status"] = "no cuff reading -- not used (predict it later with predict-ml)"
            rows.append(row)
            continue
        if site and site.lower() != "finger" and not args.any_site:
            row["status"] = f"site '{site}': the model is for fingertip PPG -- not used (--any-site)"
            rows.append(row)
            continue
        try:
            a, why, ws, _ = _capture_anchor(f, args.channel, bp, cond)
        except Exception as e:
            a, why, ws = None, f"{type(e).__name__}: {e}", []
        if a is None:
            row["status"] = f"not used: {why}"
            rows.append(row)
            continue
        odd = [len(model.unfamiliar(w)) for w in ws if w["ok"]]
        a["unfamiliar"] = float(np.median(odd)) if odd else np.nan
        a["windows"] = [w for w in ws if w["ok"]]
        row.update(status=f"used: {a['n_good']}/{a['n_windows']} windows pass", anchor=a)
        anchors.append(a)
        rows.append(row)

    print("\n  capture                                   site     cuff     windows  status")
    for r in rows:
        cuff = f"{r['cuff']['sbp']:.0f}/{r['cuff']['dbp']:.0f}" if r["cuff"] else "  -  "
        print(f"  {r['id'][:40]:40s}  {r['site'][:7]:7s}  {cuff:7s}  {r['status']}")
    if not anchors:
        sys.exit("\n  no usable labelled capture -- nothing to calibrate on")

    sb = np.array([a["bp"]["sbp"] for a in anchors])
    spread = float(sb.max() - sb.min())
    print(f"\n  {len(anchors)} labelled captures usable; SBP {sb.min():.0f}-{sb.max():.0f} "
          f"(spread {spread:.0f} mmHg)")
    unf = [a["unfamiliar"] for a in anchors if np.isfinite(a["unfamiliar"])]
    if unf:
        n_in = len(model.m["support"]["names"])
        print(f"  inputs outside the training range: median {np.median(unf):.0f} of {n_in} "
              "per window (your sensor's pulse shape vs the hospital monitor's)")

    L = [f"# Personal calibration: {os.path.basename(folder)}", "",
         f"Model: {os.path.basename(model_path)}. Usable labelled captures: {len(anchors)} "
         f"(SBP {sb.min():.0f}-{sb.max():.0f} mmHg). Each capture's calibration window is the "
         "median of its good 30 s windows.", ""]
    summary = {"n": len(anchors), "sbp_spread": spread}

    # ---- does the model track YOUR BP differences? (pairs of labelled captures)
    if len(anchors) >= 2:
        ctx_all = model.multi_context(anchors, demo)
        L += ["## Does the model follow your BP differences?", "",
              "Every pair of labelled captures: the change the model predicts from one to "
              "the other vs the change the cuff measured. Slope 1 and a high r would mean it "
              "tracks you; slope near 0 means it does not see your BP changes.", "",
              "| target | pairs | cuff change range | r | slope |", "|---|---|---|---|---|"]
        print("\n  does the model follow your BP differences? (every pair of captures)")
        for t in pm.TARGETS:
            c = ctx_all["t"][t]
            k = len(c["use"])
            x, z = [], []
            for j in range(k):
                for l in range(j + 1, k):
                    x.append(c["d_aa"][j, l])
                    z.append(c["y_a"][l] - c["y_a"][j])
            x, z = np.array(x), np.array(z)
            r = float(np.corrcoef(x, z)[0, 1]) if len(x) > 2 and x.std() > 0 and z.std() > 0 else np.nan
            slope = float(x @ z / (x @ x)) if (x @ x) > 0 else np.nan
            summary[f"track_r_{t}"], summary[f"track_slope_{t}"] = r, slope
            rng = f"{np.min(np.abs(z)):.0f}-{np.max(np.abs(z)):.0f}" if len(z) else "-"
            L.append(f"| {t.upper()} | {len(x)} | {rng} mmHg | {r:.2f} | {slope:.2f} |")
            print(f"    {t.upper()}: {len(x)} pairs, r {r:+.2f}, slope {slope:.2f}")
        L += [""]

    # ---- leave-one-capture-out
    loo = []
    if len(anchors) >= 3:
        print("\n  leave-one-capture-out: each labelled capture predicted from the others ...")
        for h, a in enumerate(anchors):
            others = [o for i, o in enumerate(anchors) if i != h]
            ctx = model.multi_context(others, demo)
            timed = all(o["t"] is not None for o in others) and a["t"] is not None
            near = (min(others, key=lambda o: abs(o["t"] - a["t"])) if timed else others[0])
            est = {"cf": [], "one": [], "multi": []}
            for w in a["windows"]:
                tn = None if a["t"] is None else a["t"] - a["w"]["t0"] / 60 + w["t0"] / 60
                cf = model.predict_calfree(w, demo)
                one = model.predict_calibrated(w, demo, near["w"], near["bp"])
                mu = model.predict_multi(w, demo, others, tn, ctx)
                est["cf"].append([cf[t][0] for t in pm.TARGETS])
                est["one"].append([one[t][0] for t in pm.TARGETS])
                est["multi"].append([mu[t][0] for t in pm.TARGETS])
            med = {k: np.median(np.array(v), axis=0) for k, v in est.items()}
            y = np.array([a["bp"][t] for t in pm.TARGETS])
            avg = np.array([np.mean([o["bp"][t] for o in others]) for t in pm.TARGETS])
            nr = np.array([near["bp"][t] for t in pm.TARGETS])
            loo.append({"id": a["id"], "cuff": y, "cuff_avg": avg, "cuff_near": nr,
                        "calfree": med["cf"], "one": med["one"], "multi": med["multi"],
                        "near_id": near["id"], "timed": timed, "unfamiliar": a["unfamiliar"],
                        "condition": a["condition"]})
        names = [("cuff_avg", "average of your other cuff readings (no model)"),
                 ("cuff_near", "your nearest-in-time other cuff reading (no model)"
                  if all(r["timed"] for r in loo) else "one other cuff reading (no model)"),
                 ("calfree", "calibration-free model"),
                 ("one", "model + 1 other reading (nearest in time)"),
                 ("multi", f"model + all {len(anchors)-1} other readings")]
        L += ["## Leave-one-capture-out test", "",
              "Each labelled capture is predicted from all the OTHER labelled captures and "
              "compared with its own cuff reading (median over its good 30 s windows). "
              "The model is worth using only where it beats the first two rows, which use "
              "no waveform at all.", "",
              "| estimate | SBP MAE | DBP MAE | MAP MAE | SBP mean error |", "|---|---|---|---|---|"]
        print("\n  mean absolute error vs each capture's own cuff (mmHg):")
        print(f"  {'':52s} SBP   DBP   MAP")
        mae = {}
        for k, lab in names:
            E = np.array([r[k] - r["cuff"] for r in loo])
            m = np.mean(np.abs(E), axis=0)
            mae[k] = m
            L.append(f"| {lab} | {m[0]:.1f} | {m[1]:.1f} | {m[2]:.1f} | {np.mean(E[:, 0]):+.1f} |")
            print(f"  {lab[:52]:52s} {m[0]:4.1f}  {m[1]:4.1f}  {m[2]:4.1f}")
        summary["loo_mae"] = {k: [float(v) for v in m] for k, m in mae.items()}
        L += ["", "Per capture (SBP/DBP, mmHg):", "",
              "| capture | condition | cuff | other cuffs, average | calibration-free | "
              "model + 1 reading | model + all others | inputs out of range |",
              "|---|---|---|---|---|---|---|---|"]
        fmt = lambda v: f"{v[0]:.0f}/{v[1]:.0f}"
        for r in loo:
            L.append(f"| {r['id']} | {r['condition'] or '-'} | {fmt(r['cuff'])} | "
                     f"{fmt(r['cuff_avg'])} | {fmt(r['calfree'])} | {fmt(r['one'])} | "
                     f"{fmt(r['multi'])} | {r['unfamiliar']:.0f} |")
        # verdict
        d_sbp = mae["cuff_avg"][0] - mae["multi"][0]
        d_dbp = mae["cuff_avg"][1] - mae["multi"][1]
        L += ["", "## Verdict", ""]
        verdict = []
        if spread < 10:
            verdict.append(f"Your labelled readings span only {spread:.0f} mmHg of SBP, so this "
                           "test cannot show whether the model follows your BP changes -- only "
                           "whether it adds noise. Add labelled captures at a clearly different "
                           "BP (after climbing stairs, a different time of day).")
        for lab, dd in (("SBP", d_sbp), ("DBP", d_dbp)):
            if dd >= 1.0:
                verdict.append(f"{lab}: the model beats your average cuff reading by {dd:.1f} "
                               "mmHg -- it adds real information for your waveforms.")
            elif dd > -1.0:
                verdict.append(f"{lab}: no real difference from your average cuff reading "
                               f"({dd:+.1f} mmHg) -- the model adds nothing measurable yet.")
            else:
                verdict.append(f"{lab}: WORSE than your average cuff reading by {-dd:.1f} mmHg -- "
                               "for your sensor the model's changes are mostly noise. Treat its "
                               "numbers as unproven; the cuff average is the better estimate.")
        if len(anchors) < 6:
            verdict.append(f"Only {len(anchors)} labelled captures: each number above is one "
                           "or two readings' worth of evidence, not a measured accuracy.")
        L += [f"- {v}" for v in verdict] + [""]
        print("\n  verdict:")
        for v in verdict:
            print("   - " + v)
    else:
        msg = (f"Only {len(anchors)} labelled capture(s): at least 3 are needed to test the "
               "calibration on readings it was not calibrated on.")
        L += [msg, ""]
        print("\n  " + msg)

    rep = args.report or os.path.join(os.getcwd(), "personal_report.md")
    with open(rep, "w") as fh:
        fh.write("\n".join(L))
    if loo:
        out_csv = os.path.splitext(rep)[0] + "_loo.csv"
        pd.DataFrame([{"capture": r["id"], "condition": r["condition"],
                       **{f"{k}_{t}": float(r[k][i]) for k in
                          ("cuff", "cuff_avg", "cuff_near", "calfree", "one", "multi")
                          for i, t in enumerate(pm.TARGETS)},
                       "inputs_out_of_range": r["unfamiliar"]} for r in loo]).to_csv(out_csv, index=False)
        print(f"\n  report: {rep}\n  per capture: {out_csv}")
    else:
        print(f"\n  report: {rep}")
    if args.save:
        out = args.personal or PERSONAL_NAME
        _save_personal(out, anchors, model_path, summary)
        print(f"  saved {len(anchors)} calibration readings to {out}: predict-ml now uses "
              f"them by default\n    py -3 ppg_calib.py predict-ml new_recording.csv")
    else:
        print("  (nothing saved: add --save to use these readings for predict-ml)")


def cmd_predict_ml(args):
    import ppg_model as pm
    files = _capture_files(args.csv)
    if not files:
        sys.exit("  no capture files to predict")
    args.csv = files
    model, model_path = _load_model(args)
    prof, demo = _load_profile(args, model_path)

    # ---- calibration readings. In order of precedence:
    #   --calib ids        captures in the database with a cuff value
    #   ppg_personal.json  saved by 'personalize --save' (all your labelled captures)
    #   profile 'calib'    ids stored with 'profile --calib'
    # One reading is ordinary calibration; several are combined the way the
    # training script's multi-reading study found best. Each calibration
    # capture contributes the median of its good 30 s windows.
    anchors, source = [], None
    cal_ids = list(args.calib or [])
    pers = None if (args.no_personal or cal_ids) else _find_first(
        [args.personal, PERSONAL_NAME,
         os.path.join(os.path.dirname(os.path.abspath(model_path)), PERSONAL_NAME)])
    if args.personal and not pers and not cal_ids and not args.no_personal:
        sys.exit(f"  no personal calibration file at {args.personal}")
    if not cal_ids and not pers and prof.get("calib"):
        pc_ = prof["calib"]
        cal_ids = list(pc_) if isinstance(pc_, list) else [x for x in str(pc_).split(",") if x]
    if cal_ids:
        source = "database"
        df = db_load(db_path(args))
        ids = df["capture_id"].astype(str)
        for cal_id in cal_ids:
            hits = df[ids.str.contains(str(cal_id).strip(), regex=False, na=False)]
            if len(hits) != 1:
                sys.exit(f"  --calib '{cal_id}' matches {len(hits)} captures in the "
                         f"database; give a unique part of one capture id")
            row = hits.iloc[0]
            if not (np.isfinite(row["cuff_sbp"]) and np.isfinite(row["cuff_dbp"])):
                sys.exit(f"  {row['capture_id']} has no cuff reading -- 'set' one first")
            bp = {"sbp": float(row["cuff_sbp"]), "dbp": float(row["cuff_dbp"])}
            if np.isfinite(row["cuff_map"]):
                bp["map"] = float(row["cuff_map"])
            else:
                bp["map"] = pm.map_from(bp["sbp"], bp["dbp"])
                print(f"  ({row['capture_id']}: MAP estimated as DBP + PP/3 -- the cuff "
                      "reported none)")
            a, why, _, _ = _capture_anchor(row["source_file"], args.channel, bp,
                                           str(row.get("condition") or ""))
            if a is None:
                sys.exit(f"  calibration capture {row['capture_id']}: {why}")
            a["id"] = str(row["capture_id"])
            anchors.append(a)
    elif pers:
        anchors, pdata = _load_personal(pers)
        source = os.path.basename(pers)
        if pdata.get("model") and pdata["model"] != os.path.basename(model_path):
            print(f"  (calibration readings were saved with {pdata['model']}; they are "
                  "re-applied to this model, which is fine)")
    for i, a in enumerate(anchors):
        print(f"  calibration {i+1}: {a['id']}  cuff {a['bp']['sbp']:.0f}/{a['bp']['dbp']:.0f}"
              + (f"  ({a['condition']})" if a.get("condition") else ""))
    if anchors:
        print(f"  ({len(anchors)} calibration reading(s) from {source}; each = median of its "
              "good 30 s windows)")
    if len(anchors) > 1:
        sb = [a["bp"]["sbp"] for a in anchors]
        print(f"  SBP spread of the calibration readings: {max(sb) - min(sb):.0f} mmHg -> " +
              ("combined as chosen by the multi-reading study"
               if model.m.get("multi_calibration") else
               "averaged (this model has no multi-reading study; run "
               "ppg_train.py ... --calib-study ppg_bp_model.json)"))

    out_rows = []
    for path in files:
        stem = _base_id(os.path.splitext(os.path.basename(path))[0])
        # A capture is never calibrated on itself: predicting your own
        # calibration cuff proves nothing.
        use = [a for a in anchors if _base_id(a["id"]) != stem and
               os.path.abspath(a.get("file") or "x") != os.path.abspath(path)]
        dropped = len(anchors) - len(use)
        ws, chan, meta = _windows(path, args.channel, pm.WIN_S)
        print(f"\n  {os.path.basename(path)}   channel {chan}   "
              f"{len(ws)} x {pm.WIN_S:.0f} s readings  ({trim_text(meta)})")
        if not ws:
            print("  " + _too_short_text(meta))
            continue
        if dropped:
            print(f"  (this capture is one of the calibration readings: calibrated on the "
                  f"other {len(use)} instead)")
        t_cap = _capture_minutes(meta.get("recorded_at"), os.path.basename(path))
        cuff = None
        if "cuff_sbp_mmhg" in meta:
            cuff = (float(meta["cuff_sbp_mmhg"]), float(meta.get("cuff_dbp_mmhg", "nan")))
            print(f"  cuff during this capture: {cuff[0]:.0f}/{cuff[1]:.0f}")
        timed = [a for a in use if a["t"] is not None]
        primary = (max(timed, key=lambda a: a["t"]) if timed and len(timed) == len(use)
                   else (use[-1] if use else None))
        cal_w = primary["w"] if primary else None
        cal_bp = primary["bp"] if primary else None
        ctx = model.multi_context(use, demo) if len(use) > 1 else None
        hdr = "   t(s)  quality      calibration-free (+/-80%)"
        if use:
            hdr += ("     calibrated (+/-80%)" if len(use) < 2 else
                    f"     calibrated, {len(use)} readings (+/-80%)")
        print(hdr)
        cf_all, ca_all = [], []
        prev_ok = None
        last_multi = None
        for w in ws:
            rec = {"file": os.path.basename(path), "t0_s": w["t0"], "ok": w["ok"],
                   "reason": w["reason"] or "", "cuff_sbp": cuff[0] if cuff else np.nan,
                   "cuff_dbp": cuff[1] if cuff else np.nan, "n_calibration": len(use)}
            if not w["ok"]:
                print(f"  {w['t0']:5.0f}  REJECTED     {pm.REJECT_TEXT[w['reason']]}")
                out_rows.append(rec)
                continue
            q = w["quality"]
            cf = model.predict_calfree(w, demo)
            line = (f"  {w['t0']:5.0f}  r={q['consistency']:.3f}  "
                    f"{cf['sbp'][0]:4.0f}/{cf['dbp'][0]:3.0f} (+/-{cf['sbp'][1]:.0f}/"
                    f"{cf['dbp'][1]:.0f})  MAP {cf['map'][0]:3.0f}")
            cf_all.append([cf[t][0] for t in pm.TARGETS])
            rec.update({f"calfree_{t}": cf[t][0] for t in pm.TARGETS})
            if use:
                if len(use) > 1:
                    ca = model.predict_multi(w, demo, use,
                                             None if t_cap is None else t_cap + w["t0"] / 60.0,
                                             ctx)
                    last_multi = ca
                else:
                    ca = model.predict_calibrated(w, demo, cal_w, cal_bp)
                line += (f"     {ca['sbp'][0]:4.0f}/{ca['dbp'][0]:3.0f} (+/-"
                         f"{ca['sbp'][1]:.0f}/{ca['dbp'][1]:.0f})  MAP {ca['map'][0]:3.0f}")
                ca_all.append([ca[t][0] for t in pm.TARGETS])
                rec.update({f"calibrated_{t}": ca[t][0] for t in pm.TARGETS})
                rec.update({"calibrated_sbp_pm80": ca["sbp"][1], "calibrated_dbp_pm80": ca["dbp"][1]})
            odd = model.unfamiliar(w)
            rec["inputs_out_of_range"] = len(odd)
            if len(odd) >= 4:
                line += f"   LOW CONFIDENCE: {len(odd)} inputs outside training range"
            print(line)
            if len(odd) >= 4 and args.verbose:
                print(f"         ({', '.join(odd)})")
            if model.detectors:
                ev = pm.detect_events(model, w, demo, cal_w, cal_bp, prev_ok)
                fired = [f"{lab} [{kind}] p={p:.2f}" for lab, kind, p, on in ev if on]
                rec["alerts"] = "; ".join(fired)
                if fired:
                    print("         ALERT: " + "; ".join(fired))
                elif args.verbose and ev:
                    print("         no alerts (" + ", ".join(
                        f"{lab.split(' (')[0]} [{kind}] {p:.2f}" for lab, kind, p, on in ev) + ")")
            prev_ok = w
            out_rows.append(rec)
        if len(use) > 1 and last_multi:
            print("  combination: " + "; ".join(
                f"{t.upper()} {pm.MULTI_TEXT.get(v[3], v[3])}" for t, v in last_multi.items()))
        if cf_all:
            m = np.median(np.array(cf_all), axis=0)
            line = f"  median        {m[0]:4.0f}/{m[1]:3.0f}                 MAP {m[2]:3.0f}"
            if ca_all:
                c = np.median(np.array(ca_all), axis=0)
                line += f"     {c[0]:4.0f}/{c[1]:3.0f}                MAP {c[2]:3.0f}"
            print(line)
            if cuff:
                print(f"  vs cuff       {m[0]-cuff[0]:+4.0f}/{m[1]-cuff[1]:+3.0f}" +
                      (f"                          {c[0]-cuff[0]:+4.0f}/{c[1]-cuff[1]:+3.0f}"
                       if ca_all else ""))
        else:
            print("  no reading passed the quality gate -- nothing to estimate")
    if args.out and out_rows:
        pd.DataFrame(out_rows).to_csv(args.out, index=False)
        print(f"\n  per-reading results: {args.out}")
    print("\n  The population model was trained on anaesthetised surgical patients"
          "\n  with an arterial line: expect it to be off by a person-specific"
          "\n  amount for you. The calibrated column is the one meant for use, and"
          "\n  it is only tested once it is checked against cuff readings it was"
          "\n  NOT calibrated on -- a capture predicting its own calibration cuff"
          "\n  proves nothing.")


def cmd_backup(args):
    path = db_path(args)
    if not os.path.exists(path):
        sys.exit(f"no database at {path}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = path.replace(".csv", f"_backup_{stamp}.csv")
    shutil.copy2(path, dest)
    print(f"  copied {path}\n      -> {dest}")


# ============================================================ cli
def main():
    ap = argparse.ArgumentParser(
        description="Persistent calibration database for PPG BP work")
    ap.add_argument("--db", default=None,
                    help=f"database file (default: {DB_NAME} beside the capture)")
    skip_help = ("drop exactly this many seconds from the start of every capture "
                 "(default: drop only the part still settling, found in the data; "
                 "0 = keep everything)")
    ap.add_argument("--skip-start", type=float, default=None, help=skip_help)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("add", help="analyse a capture and store its features")
    p.add_argument("csv", nargs="+")
    p.add_argument("--channel", default="auto",
                   choices=["auto", "ir", "red", "cancel"])
    p.add_argument("--sbp", type=float, default=None,
                   help="cuff systolic, if it was not in the CSV header")
    p.add_argument("--dbp", type=float, default=None)
    p.add_argument("--map", type=float, default=None)
    p.add_argument("--condition", default=None,
                   help="rest / isometric / cold-pressor / post-exercise")
    p.add_argument("--force", action="store_true", help="replace an existing row")
    p.add_argument("--skip-start", type=float, default=argparse.SUPPRESS, help=skip_help)
    p.set_defaults(func=cmd_add)

    p = sub.add_parser("scan", help="import every capture in a folder")
    p.add_argument("folder")
    p.add_argument("-r", "--recursive", action="store_true",
                   help="also descend into subfolders")
    p.add_argument("--channel", default="auto",
                   choices=["auto", "ir", "red", "cancel"])
    p.add_argument("--condition", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--skip-start", type=float, default=argparse.SUPPRESS, help=skip_help)
    p.set_defaults(func=cmd_scan, csv=None)

    p = sub.add_parser("set", help="attach a cuff reading to a stored capture")
    p.add_argument("capture_id", help="full id or any unique part of it")
    p.add_argument("--sbp", type=float, default=None)
    p.add_argument("--dbp", type=float, default=None)
    p.add_argument("--map", type=float, default=None)
    p.add_argument("--cuff-hr", dest="cuff_hr", type=float, default=None)
    p.add_argument("--condition", default=None,
                   help="rest / isometric / cold-pressor / post-exercise")
    p.add_argument("--notes", default=None)
    p.set_defaults(func=cmd_set, csv=None)

    p = sub.add_parser("list", help="show everything stored")
    p.set_defaults(func=cmd_list, csv=None)

    p = sub.add_parser("rebuild", help="recompute features, keep cuff readings")
    p.add_argument("--channel", default="auto",
                   choices=["auto", "ir", "red", "cancel"])
    p.add_argument("--skip-start", type=float, default=argparse.SUPPRESS, help=skip_help)
    p.set_defaults(func=cmd_rebuild, csv=None)

    p = sub.add_parser("fit", help="look for features that track pressure")
    p.add_argument("--save", action="store_true", help="write a model JSON")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_fit, csv=None)

    p = sub.add_parser("predict", help="estimate BP for a new capture")
    p.add_argument("csv", nargs=1)
    p.add_argument("--channel", default="auto",
                   choices=["auto", "ir", "red", "cancel"])
    p.add_argument("--skip-start", type=float, default=argparse.SUPPRESS, help=skip_help)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("profile", help="age/sex/height/weight for the ML model")
    p.add_argument("--age", type=float)
    p.add_argument("--sex", choices=["M", "F"])
    p.add_argument("--height", dest="height_cm", type=float, help="cm")
    p.add_argument("--weight", dest="weight_kg", type=float, help="kg")
    p.add_argument("--skin-tone", dest="skin_tone",
                   help="optional, stored for later analysis (e.g. Fitzpatrick I-VI)")
    p.add_argument("--calib", help="capture id (or unique part) to calibrate on; "
                   "several separated by commas")
    p.set_defaults(func=cmd_profile, csv=None)

    p = sub.add_parser("personalize",
                       help="calibrate the ML model on every labelled capture in a "
                            "folder, and test it leave-one-capture-out")
    p.add_argument("folder", help="folder of captures with cuff readings "
                                  "(in each file's header, or a labels.csv in the folder)")
    p.add_argument("--model", default=None, help="ppg_bp_model.json")
    p.add_argument("--labels", default=None,
                   help="CSV with columns file, sbp, dbp [, map, condition] "
                        "(default: labels.csv in the folder, if there)")
    p.add_argument("-r", "--recursive", action="store_true", help="include subfolders")
    p.add_argument("--any-site", action="store_true",
                   help="also use captures whose header says a site other than finger")
    p.add_argument("--channel", default="auto", choices=["auto", "ir", "red", "cancel"])
    p.add_argument("--report", default=None, help="report file (default personal_report.md)")
    p.add_argument("--save", action="store_true",
                   help=f"save the calibration readings to {PERSONAL_NAME} for predict-ml")
    p.add_argument("--personal", default=None, help=f"where to save (default {PERSONAL_NAME})")
    p.add_argument("--skip-start", type=float, default=argparse.SUPPRESS, help=skip_help)
    p.set_defaults(func=cmd_personalize, csv=None)

    p = sub.add_parser("predict-ml",
                       help="BP from the VitalDB-trained model, per 30 s reading")
    p.add_argument("csv", nargs="+", help="capture files, folders or patterns like new\\*.csv")
    p.add_argument("--model", default=None, help="ppg_bp_model.json")
    p.add_argument("--calib", action="append", default=None,
                   help="capture id with a cuff reading to calibrate on "
                        "(default: the one in the profile). Give it 2-3 times for "
                        "several cuff readings, ideally at different BP")
    p.add_argument("--channel", default="auto",
                   choices=["auto", "ir", "red", "cancel"])
    p.add_argument("--personal", default=None,
                   help=f"personal calibration file (default: {PERSONAL_NAME} here or "
                        "beside the model, if it exists)")
    p.add_argument("--no-personal", action="store_true",
                   help="ignore the personal calibration file")
    p.add_argument("--out", default=None, help="also write every reading to this CSV")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="name the inputs that fall outside the training range")
    p.add_argument("--skip-start", type=float, default=argparse.SUPPRESS, help=skip_help)
    p.set_defaults(func=cmd_predict_ml)

    p = sub.add_parser("backup", help="timestamped copy of the database")
    p.set_defaults(func=cmd_backup, csv=None)

    args = ap.parse_args()
    SKIP_START_S[0] = None if args.skip_start is None else max(0.0, float(args.skip_start))
    args.func(args)


if __name__ == "__main__":
    main()
