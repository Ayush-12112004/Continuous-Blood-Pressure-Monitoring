"""Helpers for bp_model_experiments.ipynb.

The notebook writes this file next to itself (cell 2), so edit it there.
It is a module rather than notebook cells because the parallel download and
feature workers import their functions by name (on Windows every worker is a
fresh Python process).
"""
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..", "core")):
    _p = os.path.abspath(_p)
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import vitaldb_fetch as vf     # labelling, PPG pre-check, resampling (unchanged)
import ppg_model as pm         # the device feature pipeline (unchanged)
import ppg_calib as pc
import ppg_train as pt         # weights, PCA, metrics, the MLP trainer (unchanged)

LIB_VERSION = "bp_exp_lib 1.9 2026-12-20"
GATE_LIB = "bp_exp_lib 1.4 2026-12-16"    # in the step-6 cache key: unchanged since 1.4, so that study is reused
FEATS_VERSION = "bp_exp_lib 1.1 2026-12-16"   # bumped only when the feature step changes
FS = 100.0                     # stored PPG rate, as in vitaldb_fetch
VARIANTS = ("short", "long")   # short = the clip's 20 s reading; long = the 30 s window
BEAT_NAMES = ["b2b_amp_cv", "b2b_trough_sd_rel", "b2b_upstroke_sd_ms",
              "b2b_width50_sd_ms", "b2b_kept_frac"]
HRV_NAMES = ["sdnn_ms", "rmssd_ms"]


def _code_id():
    """Fingerprint of your feature code (ppg_model.py + ppg_calib.py): features
    are recomputed whenever either file changes."""
    import hashlib
    h = hashlib.md5()
    for mod in (pm, pc):
        with open(mod.__file__, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:12]


CODE_ID = _code_id()
# How long one clip reading is in YOUR ppg_model.py. The version with the
# "use the last 20 s" change has WIN_S = 20 and a beat minimum that scales
# with the window (min_beats_for); older copies read 30 s and need 20 beats.
CLIP_S = float(getattr(pm, "WIN_S", 30.0))
CLIP_VARIANT = "short" if CLIP_S < 25.0 else "long"


# ============================================================ download
def ppg_abp_corr(ppg, abp, fs=FS, max_lag_s=1.0):
    """Pearson correlation of PPG and arterial pressure, both band-passed
    0.5-8 Hz (Chebyshev II), at the PPG delay (0..max_lag_s) where it is
    highest. PulseDB keeps a segment only when this is at least 0.9."""
    from scipy.signal import cheby2, sosfiltfilt
    if len(ppg) < 4 * fs or not (np.all(np.isfinite(ppg)) and np.all(np.isfinite(abp))):
        return np.nan
    sos = cheby2(4, 20, [0.5, 8.0], btype="bandpass", fs=fs, output="sos")
    a = sosfiltfilt(sos, abp)
    p = sosfiltfilt(sos, ppg)
    try:
        if pc.polarity(ppg, fs) < 0:          # same polarity rule as the device
            p = -p
    except Exception:
        pass
    best = np.nan
    for lag in range(0, int(max_lag_s * fs) + 1):
        aa = a[:len(a) - lag] if lag else a
        pp = p[lag:]
        sa, sp = aa.std(), pp.std()
        if sa > 0 and sp > 0:
            r = float(np.mean((aa - aa.mean()) * (pp - pp.mean())) / (sa * sp))
            best = r if not np.isfinite(best) else max(best, r)
    return best


def _fit_len(x, L):
    return x[:L] if len(x) >= L else np.pad(x, (0, L - len(x)), mode="edge")


def fetch_case(caseid, opts):
    """Download one case and cut it into windows (vitaldb_fetch.process_case
    with three additions: a window every opts['period'] s, labels for the
    last opts['short'] s of each window as well, and the PPG-arterial
    correlation of both). Returns (caseid, status, payload)."""
    warnings.simplefilter("ignore")
    t_start = time.time()
    try:
        vfile = vf._open_case(caseid, opts["local_dir"])
    except Exception as e:                       # network etc. -> retried next run
        return caseid, "error", f"{type(e).__name__}: {e}"
    try:
        names = set(vfile.get_track_names())
        missing = [t for t in vf.WAVE_TRACKS if t not in names]
        if missing:
            return caseid, "skip", f"no track {', '.join(missing)}"
        srate = {}
        for t in vf.WAVE_TRACKS:
            trk = vfile.find_track(t)
            srate[t] = float(trk.srate) if trk is not None and trk.srate else 500.0
        if abs(srate[vf.PLETH] - srate[vf.ART]) > 1e-6:
            return caseid, "skip", "PLETH and ART at different rates"
        fs = srate[vf.ART]
        wav = vfile.to_numpy(vf.WAVE_TRACKS, 1.0 / fs)
        ppg_all = wav[:, 0].astype(np.float64)
        abp_all = wav[:, 1].astype(np.float64)
        mon_all = None
        if all(t in names for t in vf.MON):
            mon_all = vfile.to_numpy(vf.MON, 1.0).astype(np.float64)
        del wav, vfile

        win, short = float(opts["win"]), float(opts["short"])
        both = np.isfinite(ppg_all) & np.isfinite(abp_all)
        if both.sum() < win * fs:
            return caseid, "skip", "no overlap of PLETH and ART"
        first = int(np.argmax(both))
        last = len(both) - int(np.argmax(both[::-1]))

        def mon_of(s, e):
            if mon_all is None:
                return None
            return mon_all[int(s / fs):int(np.ceil(e / fs))]

        n_win, n_short = int(win * fs), int(short * fs)
        L, Ls = int(round(win * FS)), int(round(short * FS))
        step = int(opts["period"] * fs)
        reasons, rows, ppgs = {}, [], []
        count = lambda k: reasons.__setitem__(k, reasons.get(k, 0) + 1)
        for s in range(first, last - n_win + 1, step):
            e = s + n_win
            lab, why = vf.label_abp(abp_all[s:e], fs, mon_of(s, e))
            if lab is None:
                count(why)
                continue
            ppg = ppg_all[s:e]
            why = vf.ppg_precheck(ppg, fs, lab["hr_abp"])
            if why != "ok":
                count(why)
                continue
            s2 = e - n_short
            lab2, why2 = vf.label_abp(abp_all[s2:e], fs, mon_of(s2, e))
            if lab2 is None:
                count("short_label_" + why2)
            p100 = _fit_len(vf.decimate_to(ppg, fs, FS), L)
            a100 = _fit_len(vf.decimate_to(abp_all[s:e], fs, FS), L)
            nan = float("nan")
            rows.append({
                "t0_s": s / fs, "hr_abp": lab["hr_abp"],
                "sbp_long": lab["sbp"], "dbp_long": lab["dbp"], "map_long": lab["map"],
                "sbp_short": lab2["sbp"] if lab2 else nan,
                "dbp_short": lab2["dbp"] if lab2 else nan,
                "map_short": lab2["map"] if lab2 else nan,
                "corr_long": ppg_abp_corr(p100, a100),
                "corr_short": ppg_abp_corr(p100[-Ls:], a100[-Ls:]),
            })
            ppgs.append(p100)
            count("ok")
        if not rows:
            return caseid, "skip", {"reason": "no usable windows", "reasons": reasons}

        idx = np.arange(len(rows))                  # cap, evenly spread in time
        if len(rows) > opts["max_windows"]:
            idx = np.unique(np.round(np.linspace(0, len(rows) - 1,
                                                 opts["max_windows"])).astype(int))
            reasons["capped"] = len(rows) - len(idx)
        P = np.zeros((len(idx), L), np.int16)
        sc = np.zeros(len(idx), np.float32)
        of = np.zeros(len(idx), np.float32)
        for j, i in enumerate(idx):
            P[j], sc[j], of[j] = vf.quantise(ppgs[i])
        out = {"caseid": np.full(len(idx), int(caseid), np.int32), "ppg": P,
               "ppg_scale": sc, "ppg_offset": of, "reasons": json.dumps(reasons),
               "native_fs": np.float32(fs), "win_s": np.float32(win),
               "short_s": np.float32(short), "period_s": np.float32(opts["period"]),
               "elapsed_s": np.float32(time.time() - t_start)}
        for k in rows[0]:
            out[k] = np.array([rows[i][k] for i in idx], np.float32)
        return caseid, "ok", out
    except MemoryError:
        return caseid, "error", "MemoryError (use fewer workers)"
    except Exception as e:
        import traceback
        return caseid, "skip", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"


def _load_json(path, default):
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return default


def _save_json(path, obj):
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(path + ".tmp", path)


def run_download(cache, opts, n_cases=0, test_cases=400, old_status=None,
                 workers=3, seed=7, min_age=18):
    """Download (resumable). Test patients: the ones your earlier run held out
    (old_status = its vitaldb_cache/status.json), so results stay comparable;
    without that file, the first `test_cases` usable cases in vitaldb_fetch's
    own random order. Returns (status, clinical table)."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    case_dir = os.path.join(cache, "cases")
    os.makedirs(case_dir, exist_ok=True)
    clin = vf.load_clinical(cache, opts["local_dir"])
    status_path = os.path.join(cache, "status.json")
    status = _load_json(status_path, {})
    old = _load_json(old_status, {}) if old_status else {}
    old_test = [int(c) for c, s in old.items() if s.get("split") == "test"]
    cand = vf.candidate_cases(clin, cache, opts["local_dir"], min_age)
    order = [int(c) for c in np.random.default_rng(seed).permutation(cand)]
    if old_test:
        want_test = len(old_test) if not n_cases else min(len(old_test), max(1, round(0.15 * n_cases)))
        first = [c for c in old_test if c in set(order)][:want_test]
        rest = [c for c in order if c not in set(first)]
        order = first + rest
        is_test = lambda c, n_t: c in set(old_test)
        print(f"  test patients: the {len(old_test)} held out by your earlier run "
              f"({len(first)} of them first)")
    else:
        want_test = test_cases if not n_cases else min(test_cases, max(1, round(0.15 * n_cases)))
        is_test = lambda c, n_t: n_t < want_test
        print(f"  test patients: the first {want_test} usable cases (no earlier status.json given)")
    n_ok = lambda: sum(1 for s in status.values() if s["status"] == "ok")
    n_test = lambda: sum(1 for s in status.values() if s.get("split") == "test")
    limit = n_cases if n_cases else len(order)
    todo = [c for c in order if str(c) not in status or status[str(c)]["status"] == "error"]
    print(f"  {len(cand)} candidate cases; {n_ok()} usable already done; {len(todo)} to try")
    t_start, tried, it = time.time(), 0, iter(todo)
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        running = {}

        def submit_more():
            while len(running) < max(1, workers) and n_ok() + len(running) < limit:
                try:
                    cid = next(it)
                except StopIteration:
                    return
                running[ex.submit(fetch_case, cid, opts)] = cid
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
                    path = os.path.join(case_dir, f"case_{cid:05d}.npz")
                    np.savez_compressed(path + ".tmp.npz", **payload)
                    os.replace(path + ".tmp.npz", path)
                    split = "test" if is_test(cid, n_test()) else "train"
                    status[str(cid)] = {"status": "ok", "split": split,
                                        "windows": int(len(payload["caseid"]))}
                    el, left = time.time() - t_start, min(len(todo) - tried, limit - n_ok())
                    print(f"[{n_ok():5d} usable] case {cid:5d} {split:5s}: "
                          f"{len(payload['caseid']):3d} windows  ETA {el / tried * max(left, 0) / 3600:.1f} h")
                else:
                    msg = payload if isinstance(payload, str) else payload.get("reason")
                    status[str(cid)] = {"status": st, "why": str(msg)[:300]}
                _save_json(status_path, status)
                submit_more()
        except KeyboardInterrupt:
            print("\ninterrupted -- progress is saved; run the cell again to resume")
            for f in running:
                f.cancel()
            ex.shutdown(wait=False, cancel_futures=True)
    n_err = sum(1 for s in status.values() if s["status"] == "error")
    print(f"\n{n_ok()} usable cases ({n_test()} test); {n_err} download errors (re-run to retry)")
    return status, clin


def run_featurize(cache, clin, workers=3, do_long=True):
    """Features for every downloaded case that has none yet (resumable)."""
    from multiprocessing import Pool
    case_dir, feat_dir = os.path.join(cache, "cases"), os.path.join(cache, "feats")
    os.makedirs(feat_dir, exist_ok=True)
    c = clin.set_index("caseid") if clin is not None and len(clin) else None
    jobs = []
    for f in sorted(os.listdir(case_dir)):
        if not (f.startswith("case_") and f.endswith(".npz")) or ".tmp" in f:
            continue
        cid = int(f[5:-4])
        dst = os.path.join(feat_dir, f"feats_{cid:05d}.npz")
        if os.path.exists(dst):
            d = np.load(dst, allow_pickle=False)
            if str(d["lib_version"]) == FEATS_VERSION and "code_id" in d.files and \
                    str(d["code_id"]) == CODE_ID and \
                    ((not do_long) or "ok_long" in d.files):
                continue
        h = np.nan
        if c is not None and cid in c.index and "height" in c.columns:
            h = float(pd_num(c.at[cid, "height"]))
        jobs.append((os.path.join(case_dir, f), dst, h, do_long))
    print(f"  {len(jobs)} cases to featurize")
    t0, done, n_win = time.time(), 0, 0
    if not jobs:
        return
    with Pool(max(1, workers)) as pool:
        for _, n in pool.imap_unordered(featurize_case, jobs):
            done += 1
            n_win += n
            if done % 25 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"  {done}/{len(jobs)} cases, {n_win} windows, "
                      f"ETA {el / done * (len(jobs) - done) / 60:.0f} min")


def pd_num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


# ============================================================ features
def beat_features(res, fs):
    """Beat-to-beat information that the ensemble average throws away:
    pulse-amplitude variation, trough (baseline) variation relative to the
    amplitude, and the spread of upstroke time and 50 % width across beats."""
    out = np.full(len(BEAT_NAMES), np.nan)
    keep = res.get("keep")
    if keep is None or len(keep) < 4:
        return out
    n_pre = res["n_pre"]
    amps, ups, w50 = [], [], []
    for z in keep:
        n = len(z)
        search = min(n - 2, n_pre + int(0.45 * fs))
        if search <= n_pre:
            continue
        si = n_pre + int(np.argmax(z[n_pre:search]))
        foot = int(np.argmin(z[:si])) if si > 0 else 0
        a = float(z[si] - z[foot])
        if a <= 0:
            continue
        trough = si + int(np.argmin(z[si:]))
        above = np.where(z >= z[foot] + 0.5 * a)[0]
        above = above[(above >= foot) & (above <= trough)]
        amps.append(a)
        ups.append(1000.0 * (si - foot) / fs)
        w50.append(1000.0 * (above[-1] - above[0]) / fs if len(above) > 1 else np.nan)
    if len(amps) < 4:
        return out
    amps = np.asarray(amps)
    x, pk = res["x"], res["peaks"]
    tr = [p0 + int(np.argmin(x[p0:p1])) for p0, p1 in zip(pk[:-1], pk[1:]) if p1 > p0 + 1]
    out[0] = float(np.std(amps) / np.mean(amps))
    out[1] = float(np.std(x[tr]) / np.median(amps)) if len(tr) >= 4 else np.nan
    out[2] = float(np.std(ups))
    out[3] = float(np.nanstd(w50))
    out[4] = float(len(keep) / max(1, len(res["beats"])))
    return out


def beat_features_of(sig, fs):
    """Beat-to-beat features of one reading (NaN where there are no beats)."""
    try:
        fsm = float(getattr(pm, "MODEL_FS", fs))
        x = pm.to_analysis_rate(sig, fs) if hasattr(pm, "to_analysis_rate") else sig
        out = pc.signal_features(x, fsm)
        return beat_features(out[2], fsm)
    except Exception:
        return np.full(len(BEAT_NAMES), np.nan)


def analyse_plus(sig, fs, height_cm=float("nan")):
    """Your ppg_model.analyse_window, called as it is (so the features and the
    quality verdict are exactly your device's), plus the beat-to-beat
    features."""
    w = dict(pm.analyse_window(sig, fs, clipped=0, height_cm=height_cm))
    w["beat"] = beat_features_of(sig, fs) if w.get("ok") else np.full(len(BEAT_NAMES), np.nan)
    w.setdefault("feats", {})
    w.setdefault("quality", {})
    w.setdefault("template", None)
    return w


def featurize_case(job):
    """Features of every window of one case: the last `short` s (always) and
    the whole window (when do_long). Writes feats_<case>.npz."""
    src, dst, height, do_long = job
    warnings.simplefilter("ignore")
    d = np.load(src, allow_pickle=False)
    n = len(d["caseid"])
    L = d["ppg"].shape[1]
    Ls = int(round(float(d["short_s"]) * FS))
    out = {k: d[k] for k in d.files if k not in ("ppg", "ppg_scale", "ppg_offset", "reasons")}
    out["reasons"] = np.array(str(d["reasons"]))
    for v in VARIANTS:
        if v == "long" and not do_long:
            continue
        S = np.full((n, len(pm.SHAPE_FEATURES)), np.nan, np.float32)
        T = np.full((n, pm.N_TEMPLATE), np.nan, np.float32)
        Q = np.full((n, len(vf.Q_NAMES)), np.nan, np.float32)
        B = np.full((n, len(BEAT_NAMES)), np.nan, np.float32)
        ok = np.zeros(n, bool)
        why = []
        for i in range(n):
            sig = d["ppg"][i].astype(np.float64) * float(d["ppg_scale"][i]) + float(d["ppg_offset"][i])
            if v == "short":
                sig = sig[L - Ls:]
            w = analyse_plus(sig, FS, height)
            ok[i] = bool(w["ok"])
            why.append(w.get("reason") or "ok")
            if w["feats"]:
                S[i] = pm.shape_vector(w["feats"])
            if w["template"] is not None:
                T[i] = w["template"]
            Q[i] = [w["quality"].get(k, np.nan) for k in vf.Q_NAMES]
            B[i] = w["beat"]
        out.update({f"ok_{v}": ok, f"reason_{v}": np.array(why), f"S_{v}": S,
                    f"T_{v}": T, f"Q_{v}": Q, f"B_{v}": B})
    out["feature_version"] = np.array(str(getattr(pm, "FEATURE_VERSION", "?")))
    out["lib_version"] = np.array(FEATS_VERSION)
    out["code_id"] = np.array(CODE_ID)
    np.savez_compressed(dst + ".tmp.npz", **out)
    os.replace(dst + ".tmp.npz", dst)
    return dst, n


# ============================================================ dataset
def load_dataset(feat_files, status, clin):
    """All feature files -> one dict of arrays (one row per window)."""
    parts = [dict(np.load(f, allow_pickle=False)) for f in feat_files]
    has_long = all("ok_long" in p for p in parts)
    A = {}
    keys = ["caseid", "t0_s", "hr_abp", "corr_long", "corr_short"] + \
        [f"{t}_{v}" for t in pm.TARGETS for v in VARIANTS]
    for v in (VARIANTS if has_long else ("short",)):
        keys += [f"ok_{v}", f"reason_{v}", f"S_{v}", f"T_{v}", f"Q_{v}", f"B_{v}"]
    for k in keys:
        A[k] = np.concatenate([p[k] for p in parts])
    A["caseid"] = A["caseid"].astype(int)
    A["has_long"] = has_long
    ids = sorted({str(p["code_id"]) for p in parts if "code_id" in p})
    A["code_id"] = ids[0] if len(ids) == 1 else "+".join(ids)
    A["feats_mtime"] = max(os.path.getmtime(f) for f in feat_files)
    A["test"] = np.array([status.get(str(c), {}).get("split") == "test" for c in A["caseid"]])
    A["D"] = None
    for v in (VARIANTS if has_long else ("short",)):
        tmp = {"caseid": A["caseid"], "S": A[f"S_{v}"].astype(float)}
        pt.attach_demographics(tmp, clin)       # also recomputes the stiffness index
        A[f"S_{v}"] = tmp["S"]
        A["D"] = tmp.get("D", np.full((len(A["caseid"]), len(pm.DEMO_FEATURES)), np.nan))
    for v in (VARIANTS if has_long else ("short",)):
        A[f"T_{v}"] = A[f"T_{v}"].astype(np.float32)      # the largest array: keep it compact
        for k in ("B", "Q"):
            A[f"{k}_{v}"] = A[f"{k}_{v}"].astype(float)
    return A


# ============================================================ experiments
BASE = {
    "train_var": "long",      # window the model learns from (the current model: long)
    "eval_var": CLIP_VARIANT, # window it is scored on: the clip's reading in your code
    "max_per_case": 35,       # training windows kept per case (None = all)
    "corr_min": None,         # drop TRAINING windows with PPG-ABP correlation below this
    "hrv": True,              # SDNN and RMSSD as inputs
    "demo": True,             # age, sex, height, weight, BMI as inputs
    "beat": False,            # beat-to-beat features as inputs
    "n_pcs": 8,               # template principal components for the trees
    "deriv_pcs": 0,           # PCs of the template's 1st and 2nd derivative (each)
    "alpha": 0.0,             # tail weighting (0 = ordinary training)
    "cap": 5.0,               # largest tail weight (as in ppg_train)
    "model": "hgb",           # hgb | mlp | mean
    "hgb": {},                # overrides of ppg_train.HGB_PARAMS
    "mlp": {},                # overrides of ppg_train.NN, plus "seeds"
}


def cfg_of(**kw):
    c = json.loads(json.dumps(BASE))
    for k, v in kw.items():
        if k not in c:
            raise KeyError(f"unknown setting {k}")
        c[k] = v
    return c


def _usable(A, v):
    if f"ok_{v}" not in A:
        raise RuntimeError(f"no '{v}' features: run the feature step with FEATURIZE_LONG")
    m = A[f"ok_{v}"].copy()
    for t in pm.TARGETS:
        m &= np.isfinite(A[f"{t}_{v}"])
    return m


def _cap_per_case(rows, caseid, t0, k):
    if not k:
        return rows
    keep = []
    for c in np.unique(caseid[rows]):
        r = rows[caseid[rows] == c]
        r = r[np.argsort(t0[r])]
        if len(r) > k:
            r = r[np.unique(np.round(np.linspace(0, len(r) - 1, k)).astype(int))]
        keep.append(r)
    return np.sort(np.concatenate(keep)) if keep else rows[:0]


def train_rows(A, cfg, patients):
    v = cfg["train_var"]
    m = _usable(A, v) & np.isin(A["caseid"], patients)
    if cfg["corr_min"] is not None:
        c = A[f"corr_{v}"]
        m &= np.isfinite(c) & (c >= cfg["corr_min"])
    rows = np.flatnonzero(m)
    return _cap_per_case(rows, A["caseid"], A["t0_s"], cfg["max_per_case"])


def eval_rows(A, cfg, patients):
    return np.flatnonzero(_usable(A, cfg["eval_var"]) & np.isin(A["caseid"], patients))


def _shape(A, v, cfg):
    S = A[f"S_{v}"]
    if not cfg["hrv"]:
        drop = [pm.SHAPE_FEATURES.index(k) for k in HRV_NAMES]
        S = np.delete(S, drop, axis=1)
    return S


def _derivs(T):
    n = T.shape[1]
    d1 = np.gradient(T, axis=1) * n
    return d1, np.gradient(d1, axis=1) * n


def tree_inputs(A, cfg, tr, rows):
    """Inputs of the trees for `rows` (eval variant), with the template PCA
    fitted on the training rows `tr` (train variant) only."""
    tv, ev = cfg["train_var"], cfg["eval_var"]
    parts = [_shape(A, ev, cfg)[rows]]
    if cfg["n_pcs"]:
        mu, comp, _ = pt.pca_fit(A[f"T_{tv}"][tr], cfg["n_pcs"])
        parts.append(pt.pca_apply(A[f"T_{ev}"][rows], mu, comp))
    if cfg["deriv_pcs"]:
        Dtr, Dev = _derivs(A[f"T_{tv}"][tr]), _derivs(A[f"T_{ev}"][rows])
        for a, b in zip(Dtr, Dev):
            mu, comp, _ = pt.pca_fit(a, cfg["deriv_pcs"])
            parts.append(pt.pca_apply(b, mu, comp))
    if cfg["beat"]:
        parts.append(A[f"B_{ev}"][rows])
    if cfg["demo"]:
        parts.append(A["D"][rows])
    return np.column_stack(parts)


def tree_inputs_train(A, cfg, tr):
    c = dict(cfg, eval_var=cfg["train_var"])
    return tree_inputs(A, c, tr, tr)


def sample_weights(A, cfg, tr, t):
    w = pt.subject_weights(A["caseid"][tr])
    if cfg["alpha"] > 0:
        w = w * pt.density_weights(A[f"{t}_{cfg['train_var']}"][tr], cap=cfg["cap"],
                                   alpha=cfg["alpha"])
    return w / w.mean()


def fit_predict(A, cfg, tr, te, targets):
    """Train on rows tr (train variant) and predict rows te (eval variant)."""
    tv, ev = cfg["train_var"], cfg["eval_var"]
    out = {}
    if cfg["model"] == "mean":
        for t in targets:
            w = pt.subject_weights(A["caseid"][tr])
            out[t] = np.full(len(te), np.average(A[f"{t}_{tv}"][tr], weights=w))
        return out
    if cfg["model"] == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        params = dict(pt.HGB_PARAMS, **cfg["hgb"])
        Xtr = tree_inputs_train(A, cfg, tr)
        Xte = tree_inputs(A, cfg, tr, te)
        dead = ~np.isfinite(Xtr).any(axis=0)
        Xtr[:, dead] = 0.0
        Xte[:, dead] = 0.0
        for t in targets:
            m = HistGradientBoostingRegressor(**params)
            m.fit(Xtr, A[f"{t}_{tv}"][tr], sample_weight=sample_weights(A, cfg, tr, t))
            out[t] = m.predict(Xte)
        return out
    if cfg["model"] == "mlp":
        n = len(A["caseid"])
        S_tr = _shape(A, tv, cfg)
        S_ev = _shape(A, ev, cfg)
        if cfg["beat"]:
            S_tr = np.c_[S_tr, A[f"B_{tv}"]]
            S_ev = np.c_[S_ev, A[f"B_{ev}"]]
        D = A["D"] if cfg["demo"] else np.zeros((n, 0))
        Y = {t: A[f"{t}_{tv}"] for t in pm.TARGETS}
        opts = dict(cfg["mlp"])
        seeds = opts.pop("seeds", 1)
        saved = dict(pt.NN)
        pt.NN.update({k: (tuple(v) if k == "hidden" else v) for k, v in opts.items()})
        try:
            R_ev = pm.nn_raw_inputs(S_ev[te], A[f"T_{ev}"][te], D[te])
            preds = []
            for s in range(seeds):
                d = pt.train_nn(S_tr, A[f"T_{tv}"], D, Y, tr, A["caseid"], seed=s)
                preds.append(pm.MLP(d).predict(R_ev))
        finally:
            pt.NN.clear()
            pt.NN.update(saved)
        P = np.mean(preds, axis=0)
        return {t: P[:, pm.TARGETS.index(t)] for t in targets}
    raise ValueError(cfg["model"])


def score(t, y, p):
    e = p - y
    ok = np.isfinite(e)
    y, p, e = y[ok], p[ok], e[ok]
    m = {"n": int(len(e)), "MAE": float(np.mean(np.abs(e))),
         "balanced": pt.balanced_mae(t, y, p), "ME": float(np.mean(e)),
         "SD": float(np.std(e, ddof=1)),
         "r": float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 1e-9 else np.nan,
         "R2": float(1 - np.mean(e ** 2) / np.var(y)),
         "pct5": float(100 * np.mean(np.abs(e) <= 5)),
         "pct10": float(100 * np.mean(np.abs(e) <= 10)),
         "pct15": float(100 * np.mean(np.abs(e) <= 15))}
    m["AAMI"] = bool(abs(m["ME"]) <= 5 and m["SD"] <= 8)
    m["BHS"] = pt.bhs_grade(m)
    mae = m["MAE"]
    m["IEEE1708_2014"] = "A" if mae <= 5 else "B" if mae <= 6 else "C" if mae <= 7 else "D"
    return m


class Lab:
    """Runs and remembers cross-validated experiments on the TRAINING
    patients. The test patients are touched only by final_test()."""

    def __init__(self, A, out_dir, folds=5, screen_patients=None, seed=0,
                 targets=("sbp", "dbp"), objective="average"):
        import pandas as pd
        self.A, self.out, self.folds = A, out_dir, folds
        self.targets, self.objective = list(targets), objective
        os.makedirs(os.path.join(out_dir, "oof"), exist_ok=True)
        train_p = np.unique(A["caseid"][~A["test"]])
        rng = np.random.default_rng(seed)
        if screen_patients and screen_patients < len(train_p):
            train_p = np.sort(rng.choice(train_p, screen_patients, replace=False))
        self.patients = train_p
        perm = rng.permutation(len(train_p))
        self.fold_of = {int(train_p[i]): int(k % folds) for k, i in enumerate(perm)}
        self.csv = os.path.join(out_dir, "cv_results.csv")
        self._archive_if_stale(A, out_dir)
        self.results = pd.read_csv(self.csv) if os.path.exists(self.csv) else pd.DataFrame()
        self.cfgs, self.oof, self.test_pred = {}, {}, {}

    def _archive_if_stale(self, A, out_dir):
        """Saved experiment results are reused only while the features they
        were computed from are unchanged. If ppg_model.py / ppg_calib.py
        changed (so the features were recomputed), the old results are moved
        to old_results_<time>/ and the experiments run again."""
        import shutil
        mark = os.path.join(out_dir, "features_code_id.txt")
        code = str(A.get("code_id", ""))
        if os.path.exists(self.csv):
            if os.path.exists(mark):
                with open(mark) as fh:
                    stale = fh.read().strip() != code
            else:                       # results from before this check existed
                stale = A.get("feats_mtime", 0) > os.path.getmtime(self.csv)
            if stale:
                dst = os.path.join(out_dir, time.strftime("old_results_%Y%m%d_%H%M%S"))
                os.makedirs(dst)
                old = ["cv_results.csv", "cal_results.csv", "oof"] + \
                    [f for f in os.listdir(out_dir) if f.startswith(("test_results_", "cal_test_", "gate_"))]
                for f in old:
                    if os.path.exists(os.path.join(out_dir, f)):
                        shutil.move(os.path.join(out_dir, f), dst)
                os.makedirs(os.path.join(out_dir, "oof"), exist_ok=True)
                print(f"The features were recomputed with changed code, so the earlier "
                      f"experiment results were moved to {dst} and will be run again.")
        with open(mark, "w") as fh:
            fh.write(code)

    def _key(self, cfg):
        return json.dumps({"cfg": cfg, "patients": len(self.patients), "folds": self.folds,
                           "targets": self.targets}, sort_keys=True)

    def cv(self, name, cfg, group=""):
        """Cross-validated scores of one setting (cached by name + setting)."""
        import pandas as pd
        key = self._key(cfg)
        self.cfgs[name] = cfg
        path = os.path.join(self.out, "oof", f"{name}.npz")
        if len(self.results) and ((self.results["name"] == name) &
                                  (self.results["key"] == key)).any() and os.path.exists(path):
            d = np.load(path)
            self.oof[name] = {t: d[t] for t in self.targets}
            return self.results[self.results["name"] == name]
        A, t0 = self.A, time.time()
        n = len(A["caseid"])
        pred = {t: np.full(n, np.nan) for t in self.targets}
        fold = np.array([self.fold_of.get(int(c), -1) for c in A["caseid"]])
        n_tr = []
        for k in range(self.folds):
            tr_p = self.patients[[self.fold_of[int(c)] != k for c in self.patients]]
            te_p = self.patients[[self.fold_of[int(c)] == k for c in self.patients]]
            tr = train_rows(A, cfg, tr_p)
            te = eval_rows(A, cfg, te_p)
            n_tr.append(len(tr))
            if len(np.unique(A["caseid"][tr])) < 10:
                print(f"  !! {name}: fold {k} has only {len(np.unique(A['caseid'][tr]))} "
                      f"training patients left after its filters")
            if not len(tr) or not len(te):
                continue
            P = fit_predict(A, cfg, tr, te, self.targets)
            for t in self.targets:
                pred[t][te] = P[t]
        np.savez_compressed(path, **pred)
        self.oof[name] = pred
        rows = []
        for t in self.targets:
            y = A[f"{t}_{cfg['eval_var']}"]
            m = np.isfinite(pred[t])
            s = score(t, y[m], pred[t][m])
            rows.append(dict(name=name, group=group, target=t, key=key,
                             train_windows=int(np.mean(n_tr)), seconds=round(time.time() - t0, 1), **s))
        new = pd.DataFrame(rows)
        if len(self.results):
            self.results = self.results[self.results["name"] != name]
        self.results = pd.concat([self.results, new], ignore_index=True)
        self.results.to_csv(self.csv, index=False)
        return new

    def objective_of(self, name):
        r = self.results[self.results["name"] == name]
        col = "MAE" if self.objective == "average" else "balanced"
        return float(r[col].mean())

    def table(self, names):
        import pandas as pd
        r = self.results[self.results["name"].isin(names)]
        wide = r.pivot_table(index="name", columns="target",
                             values=["MAE", "balanced", "SD", "R2"]).round(2)
        wide.columns = [f"{a} {b.upper()}" for a, b in wide.columns]
        wide["train windows/fold"] = r.groupby("name")["train_windows"].first().reindex(wide.index)
        wide["objective"] = [round(self.objective_of(nm), 3) for nm in wide.index]
        return wide.loc[[nm for nm in names if nm in wide.index]]

    def best(self, names):
        return min(names, key=self.objective_of)

    def blend(self, name, a, b, step=0.1):
        """Weighted average of two experiments' cross-validated predictions;
        the weight is chosen per target on those same training-patient
        predictions (a mild optimism, noted in the summary)."""
        import pandas as pd
        A = self.A
        ev = self.cfgs[a]["eval_var"]
        ws, pred, rows = {}, {}, []
        for t in self.targets:
            y = A[f"{t}_{ev}"]
            pa, pb = self.oof[a][t], self.oof[b][t]
            m = np.isfinite(pa) & np.isfinite(pb)
            col = "MAE" if self.objective == "average" else "balanced"
            grid = np.round(np.arange(0, 1 + 1e-9, step), 3)
            sc = [score(t, y[m], w * pa[m] + (1 - w) * pb[m])[col] for w in grid]
            ws[t] = float(grid[int(np.argmin(sc))])
            pred[t] = ws[t] * pa + (1 - ws[t]) * pb
            s = score(t, y[m], pred[t][m])
            rows.append(dict(name=name, group="blend", target=t, key=json.dumps({"blend": [a, b, ws[t]]}),
                             train_windows=0, seconds=0.0, **s))
        self.oof[name] = pred
        self.cfgs[name] = {"blend": [a, b], "weights": ws}
        new = pd.DataFrame(rows)
        if len(self.results):
            self.results = self.results[self.results["name"] != name]
        self.results = pd.concat([self.results, new], ignore_index=True)
        self.results.to_csv(self.csv, index=False)
        return ws

    def final_test(self, entries, force=False):
        """Fit each entry on ALL training patients and score it once on the
        held-out test patients. entries: {label: cfg} or {label: {"blend":
        [label_a, label_b], "weights": {...}}} (blend parts must come first)."""
        import pandas as pd
        A = self.A
        n_tr_p = len(np.unique(A["caseid"][~A["test"]]))
        n_te_p = len(np.unique(A["caseid"][A["test"]]))
        # one file per dataset size, so a trial run does not block the full run
        path = os.path.join(self.out, f"test_results_{n_tr_p}train_{n_te_p}test.csv")
        pred_path = path.replace(".csv", "_pred.npz")
        if os.path.exists(path) and not force:
            print("The test set was already used; showing the saved results. "
                  "(force=True re-runs it, but then the test is no longer untouched.)")
            if not os.path.exists(pred_path):
                # a test run by an earlier version of this notebook kept no
                # predictions; the calibrated test (step 6) needs them. The same
                # fits are repeated, so the predictions are the same; nothing is
                # chosen on them and the saved scores are shown unchanged.
                print("Re-making the test predictions for the calibrated test (the "
                      "scores shown stay the saved ones) ...")
                self._test_predictions(entries)
                np.savez_compressed(pred_path, **{f"{lab}||{t}": v[t] for lab, v in
                                                  self.test_pred.items() for t in v})
            return pd.read_csv(path)
        all_train = np.unique(A["caseid"][~A["test"]])
        test_p = np.unique(A["caseid"][A["test"]])
        preds, rows = {}, []
        for label, cfg in entries.items():
            t0 = time.time()
            if "blend" in cfg:
                a, b = cfg["blend"]
                ev = entries[a]["eval_var"]
                te = eval_rows(A, entries[a], test_p)
                P = {t: cfg["weights"][t] * preds[a][t] + (1 - cfg["weights"][t]) * preds[b][t]
                     for t in self.targets}
            else:
                ev = cfg["eval_var"]
                tr = train_rows(A, cfg, all_train)
                te = eval_rows(A, cfg, test_p)
                P = fit_predict(A, cfg, tr, te, self.targets)
            preds[label] = P
            full = {t: np.full(len(A["caseid"]), np.nan) for t in self.targets}
            for t in self.targets:
                full[t][te] = P[t]
            self.test_pred[label] = full
            for t in self.targets:
                s = score(t, A[f"{t}_{ev}"][te], P[t])
                rows.append(dict(model=label, target=t, test_patients=len(test_p),
                                 seconds=round(time.time() - t0, 1), **s))
            print(f"  {label}: done ({time.time() - t0:.0f} s)")
        res = pd.DataFrame(rows)
        res.to_csv(path, index=False)
        np.savez_compressed(pred_path,
                            **{f"{lab}||{t}": v[t] for lab, v in self.test_pred.items() for t in v})
        return res

    def _test_predictions(self, entries):
        """Test-patient predictions of each entry, as final_test makes them,
        without scoring."""
        A = self.A
        all_train = np.unique(A["caseid"][~A["test"]])
        test_p = np.unique(A["caseid"][A["test"]])
        preds = {}
        for label, cfg in entries.items():
            if "blend" in cfg:
                a, b = cfg["blend"]
                te = eval_rows(A, entries[a], test_p)
                P = {t: cfg["weights"][t] * preds[a][t] + (1 - cfg["weights"][t]) * preds[b][t]
                     for t in self.targets}
            else:
                te = eval_rows(A, cfg, test_p)
                P = fit_predict(A, cfg, train_rows(A, cfg, all_train), te, self.targets)
            preds[label] = P
            full = {t: np.full(len(A["caseid"]), np.nan) for t in self.targets}
            for t in self.targets:
                full[t][te] = P[t]
            self.test_pred[label] = full
            print(f"  {label}: predictions made")

    def load_test_pred(self):
        """The final test's predictions (for 'offset' calibration)."""
        A = self.A
        n_tr_p = len(np.unique(A["caseid"][~A["test"]]))
        n_te_p = len(np.unique(A["caseid"][A["test"]]))
        f = os.path.join(self.out, f"test_results_{n_tr_p}train_{n_te_p}test_pred.npz")
        if os.path.exists(f):
            d = np.load(f)
            for k in d.files:
                lab, t = k.split("||")
                self.test_pred.setdefault(lab, {})[t] = d[k]
        return self.test_pred


# ============================================================ calibration
# One (or several) cuff readings of a patient; every other reading of that
# patient is estimated from them. Same arithmetic as ppg_train.py:
#   constant  the cuff value
#   offset    cuff value + (calibration-free estimate now - at the cuff reading)
#   delta     cuff value + predicted change (trees on [state now - state at
#             the cuff reading, state now, demographics]), ppg_train's tracker
# with the options tested here: the cuff values as extra inputs of the
# tracker (as in PPG2BP-Net and Siamese networks), tuned trees, more training
# pairs, an average of offset and delta, and several cuff readings.
CAL_BASE = {
    "strategy": "delta",      # constant | offset | delta | mix (average of offset and delta)
    "offset_from": None,      # experiment whose calibration-free predictions drive 'offset'
    "with_cal_bp": False,     # the tracker also sees the cuff values (SBP, DBP, MAP)
    "hgb": {},                # overrides of ppg_train.HGB_PARAMS for the tracker
    "refs": 5,                # reference windows per training patient for the pairs
    "anchors": 1,             # cuff readings per patient: 1 = the middle one;
                              # 3 = at 25, 50 and 75 % of the recording (averaged)
}
TIME_BINS = [(0, 30, "0-30 min"), (30, 90, "30-90 min"), (90, 1e9, ">=90 min")]
CHANGE_BINS = [(0, 10, "change <10"), (10, 20, "change 10-20"), (20, 1e9, "change >=20")]


def cal_of(**kw):
    c = json.loads(json.dumps(CAL_BASE))
    for k, v in kw.items():
        if k not in c:
            raise KeyError(f"unknown calibration setting {k}")
        c[k] = v
    return c


def _state_all(A, cfg, tr):
    """Device features + 8 template PCs (the tracker's 'state'), for both
    windows; the PCA is fitted on the training rows only."""
    tv = cfg["train_var"]
    mu, comp, _ = pt.pca_fit(A[f"T_{tv}"][tr], pm.N_PCS)
    out = {}
    for v in (VARIANTS if A.get("has_long") else ("short",)):
        out[v] = np.c_[_shape(A, v, cfg), pt.pca_apply(A[f"T_{v}"], mu, comp)]
    return out


def _cuff(A, v, rows):
    return np.column_stack([A[f"{t}_{v}"][rows] for t in pm.TARGETS])


def tracking_pairs(A, cfg, cal, state, rows, t, seed):
    """Within-patient training pairs (reference window, other window), as
    ppg_train.delta_pairs, with the reference's cuff values when asked."""
    v = cfg["train_var"]
    rng = np.random.default_rng(seed)
    noise = cal.get("train_noise")          # [SD SBP, SD DBP] of a home cuff, or absent
    rng_n = np.random.default_rng(seed + 7919)
    g_all, t0 = A["caseid"], A["t0_s"]
    Xs, Ys, Ws = [], [], []
    for g in np.unique(g_all[rows]):
        idx = rows[g_all[rows] == g]
        if len(idx) < 2:
            continue
        idx = idx[np.argsort(t0[idx], kind="stable")]
        refs = [idx[0]] + list(rng.choice(idx[1:], size=min(cal["refs"] - 1, len(idx) - 1),
                                          replace=False))
        Xg, Yg = [], []
        for r in refs:
            o = idx[idx != r]
            if len(o) > 40:
                o = np.sort(rng.choice(o, size=40, replace=False))
            parts = [state[v][o] - state[v][r], state[v][o], A["D"][o]]
            err = np.zeros(3)
            if noise:                       # the cuff reading as a home cuff would give it
                es, ed = rng_n.normal(0, noise[0]), rng_n.normal(0, noise[1])
                err = np.array([es, ed, (es + 2 * ed) / 3.0])
            if cal["with_cal_bp"]:
                parts.append(np.repeat(_cuff(A, v, [r]) + err, len(o), axis=0))
            Xg.append(np.column_stack(parts))
            Yg.append(A[f"{t}_{v}"][o] - (A[f"{t}_{v}"][r] + err[pm.TARGETS.index(t)]))
        n = sum(len(x) for x in Xg)
        Xs += Xg
        Ys += Yg
        Ws += [np.full(len(x), 1.0 / n) for x in Xg]
    W = np.concatenate(Ws)
    return np.vstack(Xs), np.concatenate(Ys), W * len(W) / W.sum()


def fit_tracker(A, cfg, cal, state, tr, targets, seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    params = dict(pt.HGB_PARAMS, **cal["hgb"])
    out = {}
    for t in targets:
        X, y, w = tracking_pairs(A, cfg, cal, state, tr, t, seed)
        X[:, ~np.isfinite(X).any(axis=0)] = 0.0
        out[t] = HistGradientBoostingRegressor(**params).fit(X, y, sample_weight=w)
    return out


def _anchor_rows(idx_sorted, k):
    n = len(idx_sorted)
    if k <= 1:
        return [idx_sorted[n // 2]]
    qs = [0.25, 0.5, 0.75] if k == 3 else list(np.linspace(0, 1, k + 2)[1:-1])
    return list(dict.fromkeys(idx_sorted[int(round(q * (n - 1)))] for q in qs))


def calibrated_estimates(A, cfg, cal, state, tracker, rows, cf_pred, targets):
    """Estimates for every non-cuff reading in rows (eval window). Returns
    {t: estimate (n,)}, minutes to the nearest cuff reading, and the true
    change since the (middle) cuff reading."""
    v = cfg["eval_var"]
    n = len(A["caseid"])
    est = {t: np.full(n, np.nan) for t in targets}
    dt_min = np.full(n, np.nan)
    dchg = {t: np.full(n, np.nan) for t in targets}
    g_all, t0 = A["caseid"], A["t0_s"]
    for g in np.unique(g_all[rows]):
        idx = rows[g_all[rows] == g]
        idx = idx[np.argsort(t0[idx], kind="stable")]
        if len(idx) < cal["anchors"] + 1:
            continue
        anc = _anchor_rows(idx, cal["anchors"])
        o = idx[~np.isin(idx, anc)]
        if not len(o):
            continue
        dt_min[o] = np.min(np.abs(t0[o][:, None] - t0[anc][None, :]), axis=1) / 60.0
        mid = anc[len(anc) // 2]
        for t in targets:
            y = A[f"{t}_{v}"]
            dchg[t][o] = np.abs(y[o] - y[mid])
            per = []
            for a in anc:
                const = np.full(len(o), y[a])
                if cal["strategy"] == "constant":
                    per.append(const)
                    continue
                off = (y[a] + cf_pred[t][o] - cf_pred[t][a]) if cf_pred is not None else None
                if cal["strategy"] == "offset":
                    per.append(off)
                    continue
                parts = [state[v][o] - state[v][a], state[v][o], A["D"][o]]
                if cal["with_cal_bp"]:
                    parts.append(np.repeat(_cuff(A, v, [a]), len(o), axis=0))
                dl = y[a] + tracker[t].predict(np.column_stack(parts))
                per.append(dl if cal["strategy"] == "delta" else 0.5 * (dl + off))
            est[t][o] = np.mean(per, axis=0)
    return est, dt_min, dchg


def cal_score(t, y, p, dt_min, dchg):
    m = np.isfinite(p) & np.isfinite(y)
    s = score(t, y[m], p[m])
    e = np.abs(p - y)
    for lo, hi, lab in TIME_BINS:
        sel = m & (dt_min >= lo) & (dt_min < hi)
        s[lab] = float(np.mean(e[sel])) if sel.any() else np.nan
    for lo, hi, lab in CHANGE_BINS:
        sel = m & (dchg >= lo) & (dchg < hi)
        s[lab] = float(np.mean(e[sel])) if sel.any() else np.nan
    return s


def _cal_cv(self, name, cfg, cal, group=""):
    """Cross-validated calibrated scores on the training patients, same folds
    as the calibration-free experiments (cached by name + settings)."""
    import pandas as pd
    path = os.path.join(self.out, "cal_results.csv")
    if not hasattr(self, "cal_results"):
        self.cal_results = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
        self.cal_cfgs = {}
    key = json.dumps({"cfg": cfg, "cal": cal, "patients": len(self.patients),
                      "folds": self.folds, "targets": self.targets}, sort_keys=True)
    self.cal_cfgs[name] = (cfg, cal)
    r = self.cal_results
    if len(r) and ((r["name"] == name) & (r["key"] == key)).any():
        return r[r["name"] == name]
    A, t_start = self.A, time.time()
    cf = None
    if cal["strategy"] in ("offset", "mix"):
        if cal["offset_from"] not in self.oof:
            raise RuntimeError(f"run the calibration-free experiment {cal['offset_from']} first")
        cf = self.oof[cal["offset_from"]]
    n = len(A["caseid"])
    est = {t: np.full(n, np.nan) for t in self.targets}
    dt_min = np.full(n, np.nan)
    dchg = {t: np.full(n, np.nan) for t in self.targets}
    for k in range(self.folds):
        tr_p = self.patients[[self.fold_of[int(c)] != k for c in self.patients]]
        te_p = self.patients[[self.fold_of[int(c)] == k for c in self.patients]]
        tr = np.flatnonzero(_usable(A, cfg["train_var"]) & np.isin(A["caseid"], tr_p))
        te = eval_rows(A, cfg, te_p)
        state = _state_all(A, cfg, tr)
        tracker = (fit_tracker(A, cfg, cal, state, tr, self.targets, seed=k)
                   if cal["strategy"] in ("delta", "mix") else None)
        e, d, c = calibrated_estimates(A, cfg, cal, state, tracker, te, cf, self.targets)
        for t in self.targets:
            m = np.isfinite(e[t])
            est[t][m] = e[t][m]
            dchg[t][m] = c[t][m]
        dt_min[np.isfinite(d)] = d[np.isfinite(d)]
    rows = []
    for t in self.targets:
        s = cal_score(t, A[f"{t}_{cfg['eval_var']}"], est[t], dt_min, dchg[t])
        rows.append(dict(name=name, group=group, target=t, key=key,
                         seconds=round(time.time() - t_start, 1), **s))
    new = pd.DataFrame(rows)
    if len(r):
        r = r[r["name"] != name]
    self.cal_results = pd.concat([r, new], ignore_index=True)
    self.cal_results.to_csv(path, index=False)
    return new


def _cal_table(self, names):
    r = self.cal_results[self.cal_results["name"].isin(names)]
    cols = ["MAE", "SD", "balanced"] + [b[2] for b in TIME_BINS] + [b[2] for b in CHANGE_BINS]
    wide = r.pivot_table(index="name", columns="target", values=cols).round(2)
    wide.columns = [f"{a} {b.upper()}" for a, b in wide.columns]
    order = [f"{c} {t.upper()}" for c in cols for t in self.targets]
    wide = wide[[c for c in order if c in wide.columns]]
    col = "MAE" if self.objective == "average" else "balanced"
    wide["objective"] = r.groupby("name")[col].mean().reindex(wide.index).round(3)
    return wide.loc[[nm for nm in names if nm in wide.index]]


def _cal_best(self, names):
    col = "MAE" if self.objective == "average" else "balanced"
    r = self.cal_results
    return min(names, key=lambda nm: float(r[r["name"] == nm][col].mean()))


def _cal_final_test(self, entries, force=False):
    """Calibrated estimates on the held-out test patients, once: trackers
    fitted on ALL training patients; 'offset' uses the calibration-free
    predictions of final_test() (entries: {label: (cfg, cal, offset_label)})."""
    import pandas as pd
    A = self.A
    n_tr_p = len(np.unique(A["caseid"][~A["test"]]))
    n_te_p = len(np.unique(A["caseid"][A["test"]]))
    path = os.path.join(self.out, f"cal_test_{n_tr_p}train_{n_te_p}test.csv")
    if os.path.exists(path) and not force:
        print("The calibrated test was already run; showing the saved results.")
        return pd.read_csv(path)
    self.load_test_pred()
    all_train = np.unique(A["caseid"][~A["test"]])
    test_p = np.unique(A["caseid"][A["test"]])
    rows = []
    for label, (cfg, cal, off_label) in entries.items():
        t_start = time.time()
        tr = np.flatnonzero(_usable(A, cfg["train_var"]) & np.isin(A["caseid"], all_train))
        te = eval_rows(A, cfg, test_p)
        state = _state_all(A, cfg, tr)
        tracker = (fit_tracker(A, cfg, cal, state, tr, self.targets, seed=99)
                   if cal["strategy"] in ("delta", "mix") else None)
        cf = self.test_pred.get(off_label) if cal["strategy"] in ("offset", "mix") else None
        if cal["strategy"] in ("offset", "mix") and cf is None:
            print(f"  {label}: skipped (no test predictions for '{off_label}': run the "
                  f"calibration-free test first)")
            continue
        e, d, c = calibrated_estimates(A, cfg, cal, state, tracker, te, cf, self.targets)
        for t in self.targets:
            s = cal_score(t, A[f"{t}_{cfg['eval_var']}"], e[t], d, c[t])
            rows.append(dict(model=label, target=t, test_patients=len(test_p),
                             seconds=round(time.time() - t_start, 1), **s))
        print(f"  {label}: done ({time.time() - t_start:.0f} s)")
    res = pd.DataFrame(rows)
    res.to_csv(path, index=False)
    return res


Lab.cal_cv = _cal_cv
Lab.cal_table = _cal_table
Lab.cal_best = _cal_best
Lab.cal_final_test = _cal_final_test


# ============================================================ two models, one answer
# The unweighted model is best near the middle of the BP range, the
# tail-weighted ("balanced") one at the extremes. Can a switch between them,
# deciding per reading, beat both? Everything here works on the cross-validated
# (out-of-fold) predictions the experiments above already saved, so nothing is
# retrained except the extra partners and the range detectors.
#
# Ways to combine (each tuned by an inner cross-validation over patients, so
# its settings are never chosen on the readings it is scored on):
#   fixed mix        w * balanced + (1 - w) * unweighted, the same w everywhere
#   disagreement     w grows with |balanced - unweighted| (your rule)
#   range            w grows with how far the unweighted estimate is from the middle
#   detector         w grows with a classifier's probability that BP is extreme
#   learned          small trees on [unweighted, balanced] (+ the detectors)
# and two controls that use NO balanced model, to see what it really adds:
#   stretch          middle + k * (unweighted - middle)
#   learned, alone   small trees on [unweighted] (+ the detectors)
GATE_LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]   # 0 = ordinary MAE ... 1 = balanced MAE
GATE_C_Q = [0, 25, 50, 75, 90]                # where w starts to grow (percentile of z)
GATE_S = [0.0, 0.25, 0.5, 1.0]                # how fast (x the 10-90 % spread of z; 0 = a step)
GATE_WMIN = [0.0, 0.2]
GATE_WMAX = [0.25, 0.5, 0.75, 1.0]
GATE_MIX = list(np.round(np.arange(0, 1.01, 0.1), 2))
GATE_K = [0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0]
GATE_HGB = dict(loss="absolute_error", learning_rate=0.05, max_iter=150, max_leaf_nodes=15,
                min_samples_leaf=200, l2_regularization=1.0, early_stopping=False, random_state=0)
GATE_MAX_ROWS = 40000                         # rows per fit of the learned combiners
GATE_ALPHAS = [0.0, 1.0]                      # tail weighting of the learned combiners


def extreme_edges(t):
    """(low, high): BP below low or at/above high counts as 'extreme' (the
    outer ranges of ppg_train.BP_RANGES: SBP < 90 or >= 140, DBP < 50 or >= 80)."""
    r = pt.BP_RANGES[t]
    return r[0][2], r[-2][1]


def _ramp(z, c, s):
    return (z >= c).astype(float) if s <= 0 else np.clip((z - c) / s, 0.0, 1.0)


def _range_masks(t, y):
    return [(y >= lo) & (y < hi) for _, lo, hi in pt.BP_RANGES[t]]


def _mae_bal(t, y, p, masks, rows=None, min_n=20):
    """MAE and balanced MAE of p on rows (bool mask or None = all)."""
    e = np.abs(p - y)
    if rows is not None:
        e = np.where(rows, e, np.nan)
    mae = float(np.nanmean(e))
    per = []
    for m in masks:
        mm = m if rows is None else (m & rows)
        if mm.sum() >= min_n:
            per.append(float(np.mean(e[mm])))
    return mae, (float(np.mean(per)) if per else np.nan)


def _rule_params(kind, z, mid):
    """Parameter sets of one hand-made combiner (z: the gate's signal)."""
    if kind == "fixed mix":
        return [{"w": w} for w in GATE_MIX]
    if kind == "stretch":
        return [{"k": k, "mid": mid} for k in GATE_K]
    q10, q90 = np.nanpercentile(z, [10, 90])
    spread = max(q90 - q10, 1e-9)
    out = []
    for cq in GATE_C_Q:
        c = float(np.nanpercentile(z, cq))
        for s in GATE_S:
            for wmin in GATE_WMIN:
                for wmax in GATE_WMAX:
                    if wmax > wmin:
                        out.append({"c": c, "s": s * spread, "wmin": wmin, "wmax": wmax})
    return out


def _tune_rule(kind, t, y, p0, p1, D, rows, masks, lambdas):
    """Best parameters of a hand-made combiner on rows (bool mask), for each
    lambda (0 = ordinary MAE ... 1 = balanced MAE)."""
    mid = float(np.median(y[rows]))
    z = _gate_z(kind, p0, p1, D, mid)
    plist = _rule_params(kind, None if z is None else z[rows], mid)
    sc = np.array([_mae_bal(t, y, _apply_rule(kind, q, p0, p1, D, mid), masks, rows) for q in plist])
    return {lam: (plist[int(np.nanargmin((1 - lam) * sc[:, 0] + lam * sc[:, 1]))], mid)
            for lam in lambdas}


def _gate_z(kind, p0, p1, det, mid):
    if kind == "disagreement":
        return np.abs(p1 - p0)
    if kind == "range":
        return np.abs(p0 - mid)
    if kind == "detector":
        return det[:, 0] + det[:, 1]
    return None


def _apply_rule(kind, params, p0, p1, det, mid):
    if kind == "fixed mix":
        return (1 - params["w"]) * p0 + params["w"] * p1
    if kind == "stretch":
        return params["mid"] + params["k"] * (p0 - params["mid"])
    z = _gate_z(kind, p0, p1, det, mid)
    w = params["wmin"] + (params["wmax"] - params["wmin"]) * _ramp(z, params["c"], params["s"])
    return (1 - w) * p0 + w * p1


def _learned_X(kind, p0, p1, det):
    cols = [p0]
    if kind in ("learned", "learned + detectors"):
        cols.append(p1)
    if kind in ("learned + detectors", "learned alone + detectors"):
        cols += [det[:, 0], det[:, 1]]
    return np.column_stack(cols)


def _fit_learned(kind, p0, p1, det, y, groups, alpha, seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    if len(idx) > GATE_MAX_ROWS:
        idx = np.sort(rng.choice(idx, GATE_MAX_ROWS, replace=False))
    w = pt.subject_weights(groups[idx])
    if alpha > 0:
        w = w * pt.density_weights(y[idx], alpha=alpha)
    m = HistGradientBoostingRegressor(**GATE_HGB)
    return m.fit(_learned_X(kind, p0[idx], p1[idx], det[idx] if det is not None else None),
                 y[idx], sample_weight=w / w.mean())


RULES = ["fixed mix", "disagreement", "range", "detector", "stretch"]
LEARNED = ["learned", "learned + detectors", "learned alone", "learned alone + detectors"]
NEEDS_PARTNER = {"fixed mix", "disagreement", "range", "detector", "learned", "learned + detectors"}
NEEDS_DET = {"detector", "learned + detectors", "learned alone + detectors"}


def detector_oof(lab, cfg, name="det", force=False):
    """Cross-validated probabilities that BP is below / at or above the
    extreme edges (classifier trees on the tree inputs of cfg), same folds as
    the experiments. Cached in oof/<name>.npz. Returns {t: (n, 2)}."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    A = lab.A
    path = os.path.join(lab.out, "oof", f"{name}.npz")
    key = json.dumps({"cfg": cfg, "patients": len(lab.patients), "folds": lab.folds,
                      "code": str(A.get("code_id", ""))}, sort_keys=True)
    if os.path.exists(path) and not force:
        d = np.load(path)
        if str(d["key"]) == key:
            return {t: d[t] for t in lab.targets}
    params = {k: v for k, v in dict(pt.HGB_PARAMS).items() if k != "loss"}
    n = len(A["caseid"])
    out = {t: np.full((n, 2), np.nan) for t in lab.targets}
    for k in range(lab.folds):
        tr_p = lab.patients[[lab.fold_of[int(c)] != k for c in lab.patients]]
        te_p = lab.patients[[lab.fold_of[int(c)] == k for c in lab.patients]]
        tr = train_rows(A, cfg, tr_p)
        te = eval_rows(A, cfg, te_p)
        P = _detector_fit_predict(A, cfg, tr, te, lab.targets, params)
        for t in lab.targets:
            out[t][te] = P[t]
    np.savez_compressed(path, key=np.array(key), **out)
    return out


def _detector_fit_predict(A, cfg, tr, te, targets, params):
    from sklearn.ensemble import HistGradientBoostingClassifier
    Xtr = tree_inputs_train(A, cfg, tr)
    Xte = tree_inputs(A, cfg, tr, te)
    dead = ~np.isfinite(Xtr).any(axis=0)
    Xtr[:, dead] = 0.0
    Xte[:, dead] = 0.0
    out = {}
    for t in targets:
        y = A[f"{t}_{cfg['train_var']}"][tr]
        lo, hi = extreme_edges(t)
        w = pt.subject_weights(A["caseid"][tr])
        cols = []
        for lab_y in (y < lo, y >= hi):
            if lab_y.sum() < 5 or (~lab_y).sum() < 5:
                cols.append(np.full(len(te), float(lab_y.mean())))
                continue
            c = HistGradientBoostingClassifier(**params).fit(Xtr, lab_y.astype(int), sample_weight=w)
            cols.append(c.predict_proba(Xte)[:, 1])
        out[t] = np.column_stack(cols)
    return out


def _gate_rows(lab, base, partners, det, t, eval_var):
    A = lab.A
    y = A[f"{t}_{eval_var}"]
    ok = np.isfinite(y) & np.isfinite(lab.oof[base][t])
    for p in partners:
        ok &= np.isfinite(lab.oof[p][t])
    if det is not None:
        ok &= np.isfinite(det[t]).all(axis=1)
    return np.flatnonzero(ok)


def gate_study(lab, base, partners, det=None, eval_var="short", inner_folds=5, seed=0):
    """Nested cross-validated scores of every combiner (rows: target x partner
    x combiner x tuning objective). Also returns the nested predictions of the
    combiners tuned for each objective (for the figure)."""
    import pandas as pd
    from sklearn.model_selection import GroupKFold
    A = lab.A
    rows_out = []
    for t in lab.targets:
        R = _gate_rows(lab, base, partners, det, t, eval_var)
        y = A[f"{t}_{eval_var}"][R]
        g = A["caseid"][R]
        p0 = lab.oof[base][t][R]
        D = det[t][R] if det is not None else None
        masks = _range_masks(t, y)
        splits = list(GroupKFold(n_splits=inner_folds).split(R, groups=g))

        def record(partner, kind, knob, pred, params_note=""):
            mae, bal = _mae_bal(t, y, pred, masks)
            rec = dict(target=t, partner=partner, combiner=kind, tuned_for=knob,
                       MAE=mae, balanced=bal, note=params_note)
            for (nm, _, _), m in zip(pt.BP_RANGES[t], masks):
                rec[nm] = float(np.mean(np.abs(pred[m] - y[m]))) if m.sum() else np.nan
            rows_out.append(rec)

        record("-", "unweighted alone", "-", p0)
        for pn in partners:
            record(pn, "balanced alone", "-", lab.oof[pn][t][R])
        # hand-made rules: tuned per lambda, nested
        for pn in [None] + list(partners):
            p1 = lab.oof[pn][t][R] if pn else None
            for kind in RULES:
                if (kind in NEEDS_PARTNER) != (pn is not None):
                    continue
                if kind in NEEDS_DET and D is None:
                    continue
                nested = {lam: np.full(len(R), np.nan) for lam in GATE_LAMBDAS}
                q1 = p1 if p1 is not None else p0
                for itr, ite in splits:
                    trm = np.zeros(len(R), bool)
                    trm[itr] = True
                    best = _tune_rule(kind, t, y, p0, q1, D, trm, masks, GATE_LAMBDAS)
                    for lam, (params, mid) in best.items():
                        nested[lam][ite] = _apply_rule(kind, params, p0[ite], q1[ite],
                                                       None if D is None else D[ite], mid)
                for lam in GATE_LAMBDAS:
                    record(pn or "-", kind, f"lambda {lam:g}", nested[lam])
        # learned combiners: tuned by their tail weighting, nested
        for pn in [None] + list(partners):
            p1 = lab.oof[pn][t][R] if pn else p0
            for kind in LEARNED:
                if (kind in NEEDS_PARTNER) != (pn is not None):
                    continue
                if kind in NEEDS_DET and D is None:
                    continue
                for a in GATE_ALPHAS:
                    pred = np.full(len(R), np.nan)
                    for i, (itr, ite) in enumerate(splits):
                        m = _fit_learned(kind, p0[itr], p1[itr], None if D is None else D[itr],
                                         y[itr], g[itr], a, seed=seed + i)
                        pred[ite] = m.predict(_learned_X(kind, p0[ite], p1[ite],
                                                         None if D is None else D[ite]))
                    record(pn or "-", kind, f"alpha {a:g}", pred)
    return pd.DataFrame(rows_out)


def gate_diagnostics(lab, base, partner, det=None, eval_var="short"):
    """Does the disagreement between the two models say more about whether BP
    is truly extreme than the unweighted estimate itself does? AUC of each
    signal for 'truly extreme', and both models' errors by disagreement fifth."""
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    A = lab.A
    auc_rows, bin_rows = [], []
    for t in lab.targets:
        R = _gate_rows(lab, base, [partner], det, t, eval_var)
        y = A[f"{t}_{eval_var}"][R]
        p0, p1 = lab.oof[base][t][R], lab.oof[partner][t][R]
        lo, hi = extreme_edges(t)
        ext = (y < lo) | (y >= hi)
        mid = float(np.median(y))
        sig = {"disagreement |balanced - unweighted|": np.abs(p1 - p0),
               "unweighted estimate's distance from the middle": np.abs(p0 - mid),
               "balanced estimate's distance from the middle": np.abs(p1 - mid)}
        if det is not None:
            sig["detector P(extreme)"] = det[t][R].sum(axis=1)
        for nm, s in sig.items():
            auc_rows.append(dict(target=t, signal=nm,
                                 AUC=float(roc_auc_score(ext, s)) if 0 < ext.mean() < 1 else np.nan,
                                 corr_with_disagreement=float(np.corrcoef(s, sig[list(sig)[0]])[0, 1])))
        d = np.abs(p1 - p0)
        edges = np.unique(np.percentile(d, [0, 20, 40, 60, 80, 100]))
        b = np.clip(np.digitize(d, edges[1:-1]), 0, len(edges) - 2)
        for k in range(len(edges) - 1):
            m = b == k
            if not m.any():
                continue
            e0, e1 = np.abs(p0[m] - y[m]), np.abs(p1[m] - y[m])
            ws = np.linspace(0, 1, 11)
            best_w = ws[int(np.argmin([np.mean(np.abs((1 - w) * p0[m] + w * p1[m] - y[m])) for w in ws]))]
            bin_rows.append(dict(target=t, disagreement=f"{edges[k]:.1f}-{edges[k + 1]:.1f}",
                                 windows=int(m.sum()), pct_truly_extreme=float(100 * ext[m].mean()),
                                 MAE_unweighted=float(e0.mean()), MAE_balanced=float(e1.mean()),
                                 best_weight_on_balanced=float(best_w)))
    return pd.DataFrame(auc_rows), pd.DataFrame(bin_rows)


def gate_choice(res, objective):
    """Per target: the best combiner for the objective, the best that uses a
    balanced model and the best that does not (controls), from gate_study."""
    col = "MAE" if objective == "average" else "balanced"
    out = {}
    for t, r in res.groupby("target"):
        s = r.set_index(["partner", "combiner", "tuned_for"])[col].sort_values()
        comb = s.index.get_level_values(1)
        uses = s[[c in NEEDS_PARTNER or c == "balanced alone" for c in comb]]
        ctrl = s[[c not in NEEDS_PARTNER and c != "balanced alone" for c in comb]]
        out[t] = {"best": s.index[0], "score": float(s.iloc[0]),
                  "unweighted": float(s[("-", "unweighted alone", "-")]),
                  "with_balanced": (uses.index[0], float(uses.iloc[0])),
                  "without_balanced": (ctrl.index[0], float(ctrl.iloc[0]))}
    return out


def gate_figure(res, path=None):
    """Overall MAE against balanced MAE for every way of combining: each
    point is one model or combiner tuned for one objective. Lower-left is better."""
    import matplotlib.pyplot as plt
    targets = list(dict.fromkeys(res["target"]))
    fig, axes = plt.subplots(1, len(targets), figsize=(6.2 * len(targets), 5.2))
    axes = np.atleast_1d(axes)
    styles = {"balanced alone": ("o", "#7f7f7f"), "fixed mix": ("s", "#1f77b4"),
              "disagreement": ("^", "#d62728"), "range": ("v", "#ff7f0e"),
              "detector": ("D", "#9467bd"), "learned": ("P", "#2ca02c"),
              "learned + detectors": ("X", "#17becf"), "stretch": ("<", "#8c564b"),
              "learned alone": (">", "#bcbd22"), "learned alone + detectors": ("*", "#e377c2")}
    for ax, t in zip(axes, targets):
        r = res[res["target"] == t]
        u = r[r["combiner"] == "unweighted alone"].iloc[0]
        for kind, (mk, col) in styles.items():
            q = r[r["combiner"] == kind]
            if not len(q):
                continue
            ax.scatter(q["MAE"], q["balanced"], marker=mk, color=col, s=28, alpha=0.75, label=kind)
        ax.scatter([u["MAE"]], [u["balanced"]], marker="*", color="k", s=180, label="unweighted alone", zorder=5)
        ax.set_xlabel(f"{t.upper()} overall MAE (mmHg)")
        ax.set_ylabel(f"{t.upper()} balanced MAE (mmHg; mean over BP ranges)")
        ax.set_title(f"{t.upper()}: lower-left is better")
        ax.grid(alpha=0.3)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    if path:
        fig.savefig(path, dpi=130)
    return fig


def _gate_final_test(self, base_label, base_name, choices, det_cfg, eval_var="short", force=False):
    """The chosen combiners ({target: (partner, combiner, tuned_for)}) on the
    held-out test patients, once. Each is fitted on the training patients'
    cross-validated predictions; partners and detectors are trained on all
    training patients to predict the test patients."""
    import pandas as pd
    A = self.A
    n_tr_p = len(np.unique(A["caseid"][~A["test"]]))
    n_te_p = len(np.unique(A["caseid"][A["test"]]))
    path = os.path.join(self.out, f"gate_test_{n_tr_p}train_{n_te_p}test.csv")
    if os.path.exists(path) and not force:
        print("The two-model test was already run; showing the saved results.")
        return pd.read_csv(path)
    self.load_test_pred()
    if base_label not in self.test_pred:
        raise RuntimeError(f"no test predictions for '{base_label}': run step 5 first")
    all_train = np.unique(A["caseid"][~A["test"]])
    test_p = np.unique(A["caseid"][A["test"]])
    n = len(A["caseid"])
    p1_te = {}
    for partner in sorted({c[0] for c in choices.values() if c[0] != "-"}):
        cfg = self.cfgs[partner]
        te = eval_rows(A, cfg, test_p)
        P = fit_predict(A, cfg, train_rows(A, cfg, all_train), te, self.targets)
        p1_te[partner] = {t: np.full(n, np.nan) for t in self.targets}
        for t in self.targets:
            p1_te[partner][t][te] = P[t]
        print(f"  partner {partner}: trained on all training patients")
    det_te = det_tr = None
    if any(c[1] in NEEDS_DET for c in choices.values()):
        params = {k: v for k, v in dict(pt.HGB_PARAMS).items() if k != "loss"}
        te = eval_rows(A, det_cfg, test_p)
        P = _detector_fit_predict(A, det_cfg, train_rows(A, det_cfg, all_train), te, self.targets, params)
        det_te = {t: np.full((n, 2), np.nan) for t in self.targets}
        for t in self.targets:
            det_te[t][te] = P[t]
        det_tr = detector_oof(self, det_cfg)
        print("  detectors: trained on all training patients")
    rows = []
    for t, (partner, kind, knob) in choices.items():
        has_p = partner != "-"
        use_det = kind in NEEDS_DET
        # the combiner, fitted on all training rows (cross-validated predictions)
        R = _gate_rows(self, base_name, [partner] if has_p else [], det_tr if use_det else None,
                       t, eval_var)
        y = A[f"{t}_{eval_var}"][R]
        p0 = self.oof[base_name][t][R]
        p1 = self.oof[partner][t][R] if has_p else p0
        D = det_tr[t][R] if use_det else None
        masks = _range_masks(t, y)
        # test rows
        yt_all = A[f"{t}_{eval_var}"]
        ok = np.isfinite(yt_all) & np.isfinite(self.test_pred[base_label][t])
        if has_p:
            ok &= np.isfinite(p1_te[partner][t])
        if use_det:
            ok &= np.isfinite(det_te[t]).all(axis=1)
        Rt = np.flatnonzero(ok)
        yt = yt_all[Rt]
        q0 = self.test_pred[base_label][t][Rt]
        q1 = p1_te[partner][t][Rt] if has_p else q0
        Dt = det_te[t][Rt] if use_det else None
        if kind in LEARNED:
            m = _fit_learned(kind, p0, p1, D, y, A["caseid"][R], float(knob.split()[-1]))
            pr_c = m.predict(_learned_X(kind, q0, q1, Dt))
        else:
            lam = float(knob.split()[-1])
            params, mid = _tune_rule(kind, t, y, p0, p1, D, np.ones(len(y), bool), masks, [lam])[lam]
            pr_c = _apply_rule(kind, params, q0, q1, Dt, mid)
            print(f"  {t.upper()}: {kind} settings {params}")
        mt = _range_masks(t, yt)
        cand = [("unweighted alone", q0)]
        if has_p:
            cand.append((f"balanced partner alone ({partner})", q1))
        cand.append((f"{kind}, {partner}, {knob}", pr_c))
        for label, pr in cand:
            mae, bal = _mae_bal(t, yt, pr, mt)
            rec = dict(model=label, target=t, MAE=mae, balanced=bal, n=len(Rt))
            for (nm, _, _), m in zip(pt.BP_RANGES[t], mt):
                rec[nm] = float(np.mean(np.abs(pr[m] - yt[m]))) if m.sum() else np.nan
            rows.append(rec)
    res = pd.DataFrame(rows)
    res.to_csv(path, index=False)
    return res


Lab.gate_final_test = _gate_final_test


def gate_study_cached(lab, base, partners, det=None, eval_var="short"):
    """gate_study, saved in gate_results.csv and reused while nothing it
    depends on has changed."""
    import pandas as pd
    path = os.path.join(lab.out, "gate_results.csv")
    key = json.dumps({"base": base, "partners": list(partners), "det": det is not None,
                      "patients": len(lab.patients), "folds": lab.folds, "lib": GATE_LIB,
                      "code": str(lab.A.get("code_id", "")),
                      "base_cfg": lab.cfgs.get(base), "partner_cfgs": [lab.cfgs.get(p) for p in partners]},
                     sort_keys=True, default=str)
    kpath = path.replace(".csv", "_key.json")
    if os.path.exists(path) and os.path.exists(kpath):
        with open(kpath) as fh:
            if fh.read() == key:
                return pd.read_csv(path)
    res = gate_study(lab, base, partners, det=det, eval_var=eval_var)
    res.to_csv(path, index=False)
    with open(kpath, "w") as fh:
        fh.write(key)
    return res


def gate_table(res, objective, top=12, targets=None):
    """One row per (partner, combiner, tuned for): MAE and balanced MAE per
    target and the objective; best first, the unweighted model always shown."""
    col = "MAE" if objective == "average" else "balanced"
    w = res.pivot_table(index=["partner", "combiner", "tuned_for"], columns="target",
                        values=["MAE", "balanced"])
    w.columns = [f"{a} {b.upper()}" for a, b in w.columns]
    order = [f"{c} {t.upper()}" for c in ("MAE", "balanced") for t in (targets or ["sbp", "dbp"])]
    w = w[[c for c in order if c in w.columns]]
    w["objective"] = res.groupby(["partner", "combiner", "tuned_for"])[col].mean().reindex(w.index)
    w = w.sort_values("objective")
    keep = list(w.index[:top])
    for idx in w.index:
        if idx[1] in ("unweighted alone",) and idx not in keep:
            keep.append(idx)
    return w.loc[keep].round(2)


# ============================================================ step 8: a 1D CNN (a check)
# Does a small convolutional network on the 128-point average beat (plus its
# 1st and 2nd derivative, the device features and the demographics) find
# anything your trees and MLP miss? And where in the beat does it look, by BP
# range? Needs PyTorch (CPU is enough). Everything is cross-validated with the
# same patient folds as the other experiments; the test is used once.
CNN_BASE = {
    "tab": "all",             # extra inputs: "all" = device features (+HRV/beat per cfg) + demographics,
                              # "demo" = demographics only, "none" = the beat alone
    "channels": [32, 64, 64, 64],
    "kernel": 7,
    "hidden": 64,
    "dropout": 0.2,
    "epochs": 40,             # at most; stops early when the inner validation patients stop improving
    "patience": 6,
    "batch": 256,
    "lr": 2e-3,
    "weight_decay": 1e-4,
    "seeds": 1,               # networks averaged per fit
    "val_frac": 0.1,          # training patients held back for early stopping
}
_NET_CLASS = None


def have_torch():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def cnn_of(**kw):
    c = json.loads(json.dumps(CNN_BASE))
    for k, v in kw.items():
        if k not in c:
            raise KeyError(f"unknown CNN setting {k}")
        c[k] = v
    return c


def _tgrad(x):
    """np.gradient along axis 1 (edges: one-sided), differentiable."""
    import torch
    return torch.cat([x[:, 1:2] - x[:, :1], (x[:, 2:] - x[:, :-2]) / 2.0,
                      x[:, -1:] - x[:, -2:-1]], 1)


def _net_class():
    global _NET_CLASS
    if _NET_CLASS is not None:
        return _NET_CLASS
    import torch
    import torch.nn as nn

    class BeatCNN(nn.Module):
        """Template (B, 128) -> [template, 1st, 2nd derivative, position] as 4
        channels -> conv blocks -> flattened (keeps where in the beat a pattern
        is) -> 64 units; the other inputs -> 64 units; head -> SBP, DBP, MAP.
        The derivatives are computed inside, so attributions are to the beat."""

        def __init__(self, n_points, n_tab, n_out, p):
            super().__init__()
            ch = [4] + list(p["channels"])
            k = int(p["kernel"])
            layers, L = [], n_points
            for i in range(len(ch) - 1):
                layers += [nn.Conv1d(ch[i], ch[i + 1], k, padding=k // 2),
                           nn.BatchNorm1d(ch[i + 1]), nn.GELU()]
                if i < len(ch) - 2:
                    layers.append(nn.MaxPool1d(2))
                    L //= 2
            self.conv = nn.Sequential(*layers)
            h = int(p["hidden"])
            self.wave = nn.Sequential(nn.Flatten(), nn.Dropout(p["dropout"]),
                                      nn.Linear(ch[-1] * L, h), nn.GELU())
            self.tab = nn.Sequential(nn.Linear(n_tab, h), nn.GELU()) if n_tab else None
            self.head = nn.Sequential(nn.Dropout(p["dropout"]),
                                      nn.Linear(h * (2 if n_tab else 1), h), nn.GELU(),
                                      nn.Linear(h, n_out))
            self.register_buffer("chan_mu", torch.zeros(3))
            self.register_buffer("chan_sd", torch.ones(3))
            self.register_buffer("pos", torch.linspace(0.0, 1.0, n_points))

        def forward(self, T, Z):
            n = T.shape[1]
            d1 = _tgrad(T) * n
            d2 = _tgrad(d1) * n
            X = (torch.stack([T, d1, d2], 1) - self.chan_mu[None, :, None]) / self.chan_sd[None, :, None]
            X = torch.cat([X, self.pos.expand(T.shape[0], n)[:, None, :]], 1)
            w = self.wave(self.conv(X))
            if self.tab is not None:
                w = torch.cat([w, self.tab(Z)], 1)
            return self.head(w)

    _NET_CLASS = BeatCNN
    return BeatCNN


def _T(A, v, rows):
    """Templates of rows as float32 (a missing point would poison a network)."""
    return np.nan_to_num(A[f"T_{v}"][rows].astype(np.float32), nan=0.0)


def _cnn_tab(A, cfg, v, rows):
    """The CNN's other inputs for rows of window variant v (before scaling)."""
    p = cfg["cnn"]
    if p["tab"] == "none":
        return np.zeros((len(rows), 0))
    parts = []
    if p["tab"] == "all":
        parts.append(_shape(A, v, cfg)[rows])
        if cfg["beat"]:
            parts.append(A[f"B_{v}"][rows])
    if cfg["demo"] or p["tab"] == "demo":
        parts.append(A["D"][rows])
    return np.column_stack(parts).astype(float) if parts else np.zeros((len(rows), 0))


def _tab_prep_fit(Z):
    if Z.shape[1] == 0:
        return {"med": [], "nan_cols": [], "mu": [], "sd": []}
    med = np.nanmedian(Z, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    nan_cols = np.flatnonzero(~np.isfinite(Z).all(axis=0))
    X = _tab_prep_apply(Z, {"med": med, "nan_cols": nan_cols, "mu": None, "sd": None})
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    return {"med": med.tolist(), "nan_cols": nan_cols.tolist(), "mu": mu.tolist(), "sd": sd.tolist()}


def _tab_prep_apply(Z, prep):
    if Z.shape[1] == 0:
        return Z.astype(np.float32)
    med = np.asarray(prep["med"], float)
    miss = ~np.isfinite(Z)
    X = np.where(miss, med[None, :], Z)
    nc = np.asarray(prep["nan_cols"], int)
    if len(nc):
        X = np.c_[X, miss[:, nc].astype(float)]
    if prep["mu"] is not None:
        X = np.clip((X - np.asarray(prep["mu"])) / np.asarray(prep["sd"]), -6, 6)
    return X.astype(np.float32)


def _cnn_train(T, Z, Y, w, groups, p, seed, verbose=False):
    """One network. T (n,128), Z (n,k) scaled, Y (n,3) scaled, w sample
    weights. Early stopping on p['val_frac'] of the patients."""
    import copy
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pts = np.unique(groups)
    n_val = max(1, int(round(p["val_frac"] * len(pts)))) if len(pts) > 3 else 0
    val_p = rng.choice(pts, n_val, replace=False) if n_val else []
    va = np.flatnonzero(np.isin(groups, val_p))
    trn = np.flatnonzero(~np.isin(groups, val_p))
    Tt, Zt = torch.as_tensor(T, dtype=torch.float32), torch.as_tensor(Z, dtype=torch.float32)
    Yt, Wt = torch.as_tensor(Y, dtype=torch.float32), torch.as_tensor(w, dtype=torch.float32)
    net = _net_class()(T.shape[1], Z.shape[1], Y.shape[1], p)
    T_tr = T[trn]
    d1 = np.gradient(T_tr, axis=1) * T.shape[1]
    d2 = np.gradient(d1, axis=1) * T.shape[1]
    net.chan_mu.copy_(torch.tensor([T_tr.mean(), d1.mean(), d2.mean()], dtype=torch.float32))
    net.chan_sd.copy_(torch.tensor([max(T_tr.std(), 1e-6), max(d1.std(), 1e-6),
                                    max(d2.std(), 1e-6)], dtype=torch.float32))
    opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, p["epochs"]))
    best, best_state, bad, best_ep, ep = np.inf, None, 0, 0, 0
    for ep in range(int(p["epochs"])):
        net.train()
        perm = rng.permutation(trn)
        for b in range(0, len(perm), p["batch"]):
            ii = torch.as_tensor(perm[b:b + p["batch"]])
            if len(ii) < 2:
                continue
            loss = (Wt[ii, None] * (net(Tt[ii], Zt[ii]) - Yt[ii]).abs()).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if not len(va):
            best_state, best_ep = copy.deepcopy(net.state_dict()), ep
            continue
        net.eval()
        with torch.no_grad():
            P = torch.cat([net(Tt[va[i:i + 4096]], Zt[va[i:i + 4096]]) for i in range(0, len(va), 4096)])
            val = float((Wt[va, None] * (P - Yt[va]).abs()).mean())
        if verbose:
            print(f"    epoch {ep + 1}: validation {val:.4f}")
        if val < best - 1e-4:
            best, best_state, bad, best_ep = val, copy.deepcopy(net.state_dict()), 0, ep
        else:
            bad += 1
            if bad >= p["patience"]:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, {"epochs_run": ep + 1, "best_epoch": best_ep + 1, "val_loss": float(best)}


def cnn_fit(A, cfg, tr, seed=0):
    """Networks (cfg['cnn']['seeds'] of them) trained on rows tr (train
    variant). Returns a bundle {nets, prep, y_mu, y_sd, T0, info}."""
    tv, p = cfg["train_var"], cfg["cnn"]
    T = _T(A, tv, tr)
    Zraw = _cnn_tab(A, cfg, tv, tr)
    prep = _tab_prep_fit(Zraw)
    Z = _tab_prep_apply(Zraw, prep)
    Y = np.column_stack([A[f"{t}_{tv}"][tr] for t in pm.TARGETS]).astype(float)
    y_mu, y_sd = Y.mean(axis=0), Y.std(axis=0)
    w = pt.subject_weights(A["caseid"][tr])
    nets, info = [], []
    for s in range(int(p["seeds"])):
        net, inf = _cnn_train(T, Z, (Y - y_mu) / y_sd, w, A["caseid"][tr], p, seed=1000 * seed + s)
        nets.append(net)
        info.append(inf)
    return {"nets": nets, "prep": prep, "y_mu": y_mu.tolist(), "y_sd": y_sd.tolist(),
            "T0": T.mean(axis=0).tolist(), "info": info, "cnn": p,
            "n_points": int(T.shape[1]), "n_tab": int(Z.shape[1])}


def cnn_predict(A, cfg, bundle, rows, v=None):
    """{target: estimate} for rows of window variant v (default: eval)."""
    import torch
    v = v or cfg["eval_var"]
    T = torch.as_tensor(_T(A, v, rows))
    Z = torch.as_tensor(_tab_prep_apply(_cnn_tab(A, cfg, v, rows), bundle["prep"]), dtype=torch.float32)
    outs = []
    with torch.no_grad():
        for net in bundle["nets"]:
            net.eval()
            outs.append(torch.cat([net(T[i:i + 8192], Z[i:i + 8192])
                                   for i in range(0, len(rows), 8192)]).numpy())
    P = np.mean(outs, axis=0) * np.asarray(bundle["y_sd"]) + np.asarray(bundle["y_mu"])
    return {t: P[:, pm.TARGETS.index(t)] for t in pm.TARGETS}


def cnn_save(bundle, path):
    import torch
    torch.save({"states": [n.state_dict() for n in bundle["nets"]],
                **{k: v for k, v in bundle.items() if k != "nets"}}, path)


def cnn_load(path):
    import torch
    d = torch.load(path, weights_only=True)
    nets = []
    for st in d["states"]:
        net = _net_class()(d["n_points"], d["n_tab"], len(pm.TARGETS), d["cnn"])
        net.load_state_dict(st)
        net.eval()
        nets.append(net)
    out = {k: v for k, v in d.items() if k != "states"}
    out["nets"] = nets
    return out


def integrated_gradients(bundle, A, cfg, rows, t, v=None, steps=32, batch=512):
    """Integrated gradients of the target-t estimate (mmHg) with respect to
    the beat template, from the training patients' average beat (the other
    inputs held at their real values), averaged over the bundle's networks.
    Returns (attribution (n,128) in mmHg, push (n,)): push = estimate with
    this beat - estimate with the average beat, which the attribution sums to."""
    import torch
    v = v or cfg["eval_var"]
    k = pm.TARGETS.index(t)
    sd = float(bundle["y_sd"][k])
    T_all = torch.as_tensor(_T(A, v, rows))
    Z_all = torch.as_tensor(_tab_prep_apply(_cnn_tab(A, cfg, v, rows), bundle["prep"]), dtype=torch.float32)
    T0 = torch.as_tensor(np.asarray(bundle["T0"], np.float32))[None, :]
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    ig = np.zeros(tuple(T_all.shape), np.float32)
    push = np.zeros(len(rows), np.float32)
    for net in bundle["nets"]:
        net.eval()
        for i in range(0, len(rows), batch):
            T, Z = T_all[i:i + batch], Z_all[i:i + batch]
            g_sum = torch.zeros_like(T)
            for a in alphas:
                x = (T0 + a * (T - T0)).requires_grad_(True)
                g, = torch.autograd.grad(net(x, Z)[:, k].sum(), x)
                g_sum += g
            ig[i:i + batch] += ((T - T0) * g_sum / steps).numpy() * sd
            with torch.no_grad():
                push[i:i + batch] += (net(T, Z)[:, k] - net(T0.expand_as(T), Z)[:, k]).numpy() * sd
    n = len(bundle["nets"])
    return ig / n, push / n


def _cnn_paths(out, name, k):
    d = os.path.join(out, "cnn")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{name}_fold{k}.pt")


def _cnn_cv(self, name, cfg, group="8 cnn"):
    """Cross-validated CNN, same folds as the other experiments; keeps each
    fold's networks (for the attribution maps). Cached like Lab.cv."""
    import pandas as pd
    key = self._key(cfg)
    self.cfgs[name] = cfg
    path = os.path.join(self.out, "oof", f"{name}.npz")
    nets_ok = all(os.path.exists(_cnn_paths(self.out, name, k)) for k in range(self.folds))
    if len(self.results) and ((self.results["name"] == name) & (self.results["key"] == key)).any() \
            and os.path.exists(path) and nets_ok:
        d = np.load(path)
        self.oof[name] = {t: d[t] for t in self.targets}
        return self.results[self.results["name"] == name]
    A, t0 = self.A, time.time()
    n = len(A["caseid"])
    pred = {t: np.full(n, np.nan) for t in self.targets}
    n_tr, eps = [], []
    for k in range(self.folds):
        tk = time.time()
        tr_p = self.patients[[self.fold_of[int(c)] != k for c in self.patients]]
        te_p = self.patients[[self.fold_of[int(c)] == k for c in self.patients]]
        tr, te = train_rows(A, cfg, tr_p), eval_rows(A, cfg, te_p)
        n_tr.append(len(tr))
        if not len(tr) or not len(te):
            continue
        b = cnn_fit(A, cfg, tr, seed=k)
        cnn_save(b, _cnn_paths(self.out, name, k))
        P = cnn_predict(A, cfg, b, te)
        for t in self.targets:
            pred[t][te] = P[t]
        eps += [i["best_epoch"] for i in b["info"]]
        print(f"    {name} fold {k + 1}/{self.folds}: {len(tr)} training windows, best epoch "
              f"{[i['best_epoch'] for i in b['info']]}, {time.time() - tk:.0f} s")
    np.savez_compressed(path, **pred)
    self.oof[name] = pred
    rows = []
    for t in self.targets:
        y = A[f"{t}_{cfg['eval_var']}"]
        m = np.isfinite(pred[t])
        rows.append(dict(name=name, group=group, target=t, key=key, train_windows=int(np.mean(n_tr)),
                         seconds=round(time.time() - t0, 1), **score(t, y[m], pred[t][m])))
    new = pd.DataFrame(rows)
    if len(self.results):
        self.results = self.results[self.results["name"] != name]
    self.results = pd.concat([self.results, new], ignore_index=True)
    self.results.to_csv(self.csv, index=False)
    return new


def range_table(lab, names, targets=None):
    """MAE (and bias) by true BP range of saved cross-validated predictions."""
    import pandas as pd
    out = []
    for nm in names:
        if nm not in lab.oof:
            continue
        cfg = lab.cfgs.get(nm, {})
        ev = lab.cfgs[cfg["blend"][0]]["eval_var"] if "blend" in cfg else cfg["eval_var"]
        for t in (targets or lab.targets):
            y, p = lab.A[f"{t}_{ev}"], lab.oof[nm][t]
            for r in pt.range_errors(t, y, p):
                out.append({"name": nm, "target": t, "range": r["range"], "windows": r["windows"],
                            "MAE": r["MAE"], "bias": r["bias"]})
    if not out:
        return pd.DataFrame()
    df = pd.DataFrame(out)
    w = df.pivot_table(index=["target", "range"], columns="name", values="MAE", sort=False)
    return w[[n for n in names if n in w.columns]]


# ---------- how the beat differs between BP ranges (no network needed)
RANGE_COLORS = {"sbp": ["#2166ac", "#8c8c8c", "#f4a582", "#d6604d", "#8b0000"],
                "dbp": ["#2166ac", "#67a9cf", "#8c8c8c", "#d6604d", "#8b0000"],
                "map": ["#2166ac", "#8c8c8c", "#d6604d", "#8b0000"]}
NORMAL_RANGE = {"sbp": 1, "dbp": 2, "map": 2}     # index in ppg_train.BP_RANGES


def _wmean_rows(X, g):
    """Mean of rows with every patient counting the same."""
    w = pt.subject_weights(g)
    return (X * w[:, None]).sum(axis=0) / w.sum()


def shape_by_range(lab, t, v=None):
    """Patient-weighted mean template and 2nd derivative per true-BP range
    (training patients, their clip readings)."""
    A = lab.A
    v = v or BASE["eval_var"]
    rows = eval_rows(A, {"eval_var": v}, lab.patients)
    y = A[f"{t}_{v}"][rows]
    T = A[f"T_{v}"][rows].astype(float)
    _, d2 = _derivs(T)
    out = []
    for (lab_r, lo, hi) in pt.BP_RANGES[t]:
        m = (y >= lo) & (y < hi)
        if m.sum() < 20:
            out.append(None)
            continue
        g = A["caseid"][rows][m]
        out.append({"range": lab_r, "n": int(m.sum()), "patients": int(len(np.unique(g))),
                    "T": _wmean_rows(T[m], g), "d2": _wmean_rows(d2[m], g)})
    return out


def age_confound(lab, t="sbp", v=None, bands=((0, 50), (50, 65), (65, 200))):
    """Is the 'high-BP beat' just an 'older beat'? Within each age band: the
    mean template of high BP minus that of normal BP; and, within normal BP,
    the oldest band minus the youngest. Returns a table and the curves."""
    import pandas as pd
    A = lab.A
    v = v or BASE["eval_var"]
    rows = eval_rows(A, {"eval_var": v}, lab.patients)
    y = A[f"{t}_{v}"][rows]
    age = A["D"][rows, pm.DEMO_FEATURES.index("age")]
    T = A[f"T_{v}"][rows].astype(float)
    g = A["caseid"][rows]
    rngs = pt.BP_RANGES[t]
    nrm = rngs[NORMAL_RANGE[t]]
    hi_lo = extreme_edges(t)[1]
    normal = (y >= nrm[1]) & (y < nrm[2])
    high = y >= hi_lo
    curves, rows_out = {}, []
    for a0, a1 in bands:
        ab = (age >= a0) & (age < a1)
        lab_b = f"age {a0}-{a1 - 1}" if a1 < 200 else f"age {a0}+"
        nh, nn_ = int((ab & high).sum()), int((ab & normal).sum())
        curves[lab_b] = None
        if nh >= 20 and nn_ >= 20:
            curves[lab_b] = (_wmean_rows(T[ab & high], g[ab & high])
                             - _wmean_rows(T[ab & normal], g[ab & normal]))
        rows_out.append({"age band": lab_b, f"windows {t.upper()} >= {hi_lo:g}": nh,
                         f"windows {nrm[0]}": nn_})
    young = normal & (age < bands[0][1])
    old = normal & (age >= bands[-1][0])
    age_curve = None
    if young.sum() >= 20 and old.sum() >= 20:
        age_curve = _wmean_rows(T[old], g[old]) - _wmean_rows(T[young], g[young])
    tab = pd.DataFrame(rows_out)
    tab["size of the high-vs-normal difference (RMS)"] = [
        float(np.sqrt(np.mean(curves[b] ** 2))) if curves[b] is not None else np.nan for b in tab["age band"]]
    tab["correlation with the old-vs-young difference"] = [
        float(np.corrcoef(curves[b], age_curve)[0, 1]) if (curves[b] is not None and age_curve is not None)
        else np.nan for b in tab["age band"]]
    if age_curve is not None:
        tab.loc[len(tab)] = {"age band": "old - young (normal BP)",
                             "size of the high-vs-normal difference (RMS)": float(np.sqrt(np.mean(age_curve ** 2)))}
    for c in tab.columns[1:3]:
        tab[c] = tab[c].astype("Int64")
    return tab, curves, age_curve


def cnn_maps(lab, name, v=None, n_per_range=500, steps=32, seed=0):
    """Attribution maps of the CNN `name`, from each fold's networks on that
    fold's held-out patients: per target and true-BP range, the mean
    integrated gradient over the beat, the mean 'push' of the beat shape
    (estimate with this beat - with the average beat), and how alike the
    maps of different folds are. Cached in exp_results/cnn/."""
    import pandas as pd
    A, cfg = lab.A, lab.cfgs[name]
    v = v or cfg["eval_var"]
    cache = os.path.join(lab.out, "cnn", f"maps_{name}.npz")
    nets = [_cnn_paths(lab.out, name, k) for k in range(lab.folds)]
    key = json.dumps({"cfg": cfg, "n": n_per_range, "steps": steps, "v": v, "folds": lab.folds,
                      "patients": len(lab.patients), "targets": lab.targets,
                      "nets": [round(os.path.getmtime(f)) for f in nets]}, sort_keys=True)
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=False)
        if str(d["key"]) == key:
            return {k: d[k] for k in d.files}
    rng = np.random.default_rng(seed)
    out = {"key": np.array(key)}
    for t in lab.targets:
        R = len(pt.BP_RANGES[t])
        maps = np.full((lab.folds, R, A[f"T_{v}"].shape[1]), np.nan)
        push = np.full((lab.folds, R), np.nan)
        true_dev = np.full((lab.folds, R), np.nan)
        nrows = np.zeros((lab.folds, R), int)
        for k in range(lab.folds):
            b = cnn_load(_cnn_paths(lab.out, name, k))
            te_p = lab.patients[[lab.fold_of[int(c)] == k for c in lab.patients]]
            te = eval_rows(A, cfg, te_p)
            y = A[f"{t}_{v}"][te]
            for r, (_, lo, hi) in enumerate(pt.BP_RANGES[t]):
                idx = te[(y >= lo) & (y < hi)]
                if len(idx) < 20:
                    continue
                if len(idx) > n_per_range:
                    idx = np.sort(rng.choice(idx, n_per_range, replace=False))
                ig, ps = integrated_gradients(b, A, cfg, idx, t, v=v, steps=steps)
                maps[k, r] = ig.mean(axis=0)
                push[k, r] = ps.mean()
                true_dev[k, r] = float(np.mean(A[f"{t}_{v}"][idx])) - float(b["y_mu"][pm.TARGETS.index(t)])
                nrows[k, r] = len(idx)
        out[f"{t}_maps"], out[f"{t}_push"] = maps, push
        out[f"{t}_true_dev"], out[f"{t}_n"] = true_dev, nrows
    np.savez_compressed(cache, **out)
    return out


def _nanmean(x):
    x = np.asarray(x, float)
    return float(np.mean(x[np.isfinite(x)])) if np.isfinite(x).any() else np.nan


def maps_table(lab, maps):
    """Per target and range: readings used, how far true BP is from the
    training mean, how far the beat shape moves the CNN's estimate, and how
    alike the folds' maps are (mean correlation between folds)."""
    import pandas as pd
    rows = []
    for t in lab.targets:
        M = maps[f"{t}_maps"]
        for r, (lab_r, _, _) in enumerate(pt.BP_RANGES[t]):
            ok = [k for k in range(M.shape[0]) if np.isfinite(M[k, r]).all()]
            cors = [np.corrcoef(M[a, r], M[b, r])[0, 1] for i, a in enumerate(ok) for b in ok[i + 1:]]
            rows.append({"target": t.upper(), "range": lab_r, "readings": int(maps[f"{t}_n"][:, r].sum()),
                         "true BP - training mean": _nanmean(maps[f"{t}_true_dev"][:, r]),
                         "estimate moved by the beat shape": _nanmean(maps[f"{t}_push"][:, r]),
                         "folds agree (r)": float(np.mean(cors)) if cors else np.nan})
    return pd.DataFrame(rows)


def shape_figure(lab, maps=None, path=None, v=None):
    """Per target (rows): mean beat per true-BP range; its difference from
    the normal range; the same for the 2nd derivative; and (with maps) where
    the CNN looks: mean integrated gradient per range, folds averaged."""
    import matplotlib.pyplot as plt
    ncol = 4 if maps is not None else 3
    fig, axes = plt.subplots(len(lab.targets), ncol, figsize=(4.2 * ncol, 3.3 * len(lab.targets)),
                             squeeze=False)
    for i, t in enumerate(lab.targets):
        sh = shape_by_range(lab, t, v)
        nrm = sh[NORMAL_RANGE[t]]
        cols = RANGE_COLORS[t]
        for r, s in enumerate(sh):
            if s is None:
                continue
            x = np.linspace(0, 0.8, len(s["T"]))
            lw = 2.2 if r == NORMAL_RANGE[t] else 1.4
            lab_r = f"{s['range']} ({s['patients']} pts)"
            axes[i, 0].plot(x, s["T"], color=cols[r], lw=lw, label=lab_r)
            if nrm is not None and r != NORMAL_RANGE[t]:
                axes[i, 1].plot(x, s["T"] - nrm["T"], color=cols[r], lw=lw)
                axes[i, 2].plot(x, s["d2"] - nrm["d2"], color=cols[r], lw=lw)
            if maps is not None:
                Mk = maps[f"{t}_maps"][:, r]
                ok = np.isfinite(Mk).all(axis=1)
                M = Mk[ok].mean(axis=0) if ok.any() else None
                if M is not None:      # shown smoothed over 5 points; point-by-point maps are noisy
                    axes[i, 3].plot(x, np.convolve(M, np.ones(5) / 5, mode="same"), color=cols[r], lw=lw)
        axes[i, 0].set_title(f"{t.upper()}: mean beat per true BP range")
        axes[i, 1].set_title("beat minus the normal range")
        axes[i, 2].set_title("2nd derivative minus the normal range")
        axes[i, 0].legend(fontsize=7, frameon=False)
        for j in (1, 2):
            axes[i, j].axhline(0, color="#444444", lw=0.6)
        if maps is not None:
            axes[i, 3].set_title("where the CNN looks (mmHg per point, smoothed)")
            axes[i, 3].axhline(0, color="#444444", lw=0.6)
        for ax in axes[i]:
            ax.set_xlabel("time from the foot (fraction of the beat)")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


def age_figure(curves, age_curve, t="sbp", path=None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    shades = ["#f4a582", "#d6604d", "#8b0000"]
    for (b, c), col in zip(curves.items(), shades):
        if c is not None:
            ax.plot(np.linspace(0, 0.8, len(c)), c, color=col, lw=1.6, label=f"high {t.upper()} - normal, {b}")
    if age_curve is not None:
        ax.plot(np.linspace(0, 0.8, len(age_curve)), age_curve, color="#2166ac", lw=2.2, ls="--",
                label="oldest - youngest band, normal BP")
    ax.axhline(0, color="#444444", lw=0.6)
    ax.set_xlabel("time from the foot (fraction of the beat)")
    ax.set_ylabel("difference in mean beat")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


# ---------- features from the places the CNN looks
def choose_regions(importance, n_regions=4, width=9):
    """Centres of the n most important, non-overlapping stretches of the beat
    (importance smoothed over `width` points). Returns [(start, end)]."""
    imp = np.convolve(importance, np.ones(width) / width, mode="same")
    n, half, picked = len(imp), width // 2, []
    for c in np.argsort(imp)[::-1]:
        if all(abs(c - p) >= width for p in picked):
            picked.append(int(c))
        if len(picked) == n_regions:
            break
    return [(max(0, c - half), min(n, c + half + 1)) for c in sorted(picked)]


def region_features(T, regions):
    """Mean of the beat, its 1st and its 2nd derivative over each region."""
    d1, d2 = _derivs(T.astype(float))
    return np.column_stack([X[:, s:e].mean(axis=1) for (s, e) in regions for X in (T, d1, d2)])


def _importance(bundle, A, cfg, rows, targets, v, n_sample, seed):
    """Mean |integrated gradient| over the beat, summed over targets (each
    scaled to its total), on a sample of rows."""
    rng = np.random.default_rng(seed)
    if len(rows) > n_sample:
        rows = np.sort(rng.choice(rows, n_sample, replace=False))
    imp = 0.0
    for t in targets:
        ig, _ = integrated_gradients(bundle, A, cfg, rows, t, v=v, steps=16)
        a = np.abs(ig).mean(axis=0)
        imp = imp + a / max(a.sum(), 1e-12)
    return imp


def _hgb_with_extra(A, cfg, tr, te, targets, Xtr_extra, Xte_extra):
    from sklearn.ensemble import HistGradientBoostingRegressor
    params = dict(pt.HGB_PARAMS, **cfg["hgb"])
    Xtr = np.c_[tree_inputs_train(A, cfg, tr), Xtr_extra]
    Xte = np.c_[tree_inputs(A, cfg, tr, te), Xte_extra]
    dead = ~np.isfinite(Xtr).any(axis=0)
    Xtr[:, dead] = 0.0
    Xte[:, dead] = 0.0
    out = {}
    for t in targets:
        m = HistGradientBoostingRegressor(**params)
        m.fit(Xtr, A[f"{t}_{cfg['train_var']}"][tr], sample_weight=sample_weights(A, cfg, tr, t))
        out[t] = m.predict(Xte)
    return out


def _region_cv(self, name, cnn_name, tree_cfg, n_regions=4, width=9, n_sample=3000, group="8 cnn"):
    """Your best trees plus 'region features' (mean beat, 1st and 2nd
    derivative over the n stretches of the beat where the CNN looks most).
    The stretches are chosen inside each fold, from that fold's network on
    that fold's TRAINING patients, so the held-out patients play no part."""
    import pandas as pd
    spec = {"tree_cfg": tree_cfg, "cnn": cnn_name, "cnn_cfg": self.cfgs[cnn_name],
            "n_regions": n_regions, "width": width, "n_sample": n_sample}
    key = json.dumps({"regions": spec, "patients": len(self.patients), "folds": self.folds,
                      "targets": self.targets}, sort_keys=True)
    self.cfgs[name] = dict(tree_cfg, regions_from=cnn_name)
    path = os.path.join(self.out, "oof", f"{name}.npz")
    rpath = os.path.join(self.out, "cnn", f"{name}_regions.json")
    if len(self.results) and ((self.results["name"] == name) & (self.results["key"] == key)).any() \
            and os.path.exists(path) and os.path.exists(rpath):
        d = np.load(path)
        self.oof[name] = {t: d[t] for t in self.targets}
        return self.results[self.results["name"] == name], _load_json(rpath, {})
    A, t0 = self.A, time.time()
    pred = {t: np.full(len(A["caseid"]), np.nan) for t in self.targets}
    regions, n_tr = {}, []
    for k in range(self.folds):
        tr_p = self.patients[[self.fold_of[int(c)] != k for c in self.patients]]
        te_p = self.patients[[self.fold_of[int(c)] == k for c in self.patients]]
        tr, te = train_rows(A, tree_cfg, tr_p), eval_rows(A, tree_cfg, te_p)
        n_tr.append(len(tr))
        b = cnn_load(_cnn_paths(self.out, cnn_name, k))
        imp = _importance(b, A, self.cfgs[cnn_name], tr, self.targets, tree_cfg["train_var"], n_sample, k)
        reg = choose_regions(imp, n_regions, width)
        regions[str(k)] = reg
        P = _hgb_with_extra(A, tree_cfg, tr, te, self.targets,
                            region_features(A[f"T_{tree_cfg['train_var']}"][tr], reg),
                            region_features(A[f"T_{tree_cfg['eval_var']}"][te], reg))
        for t in self.targets:
            pred[t][te] = P[t]
        print(f"    {name} fold {k + 1}/{self.folds}: regions {reg}")
    np.savez_compressed(path, **pred)
    _save_json(rpath, regions)
    self.oof[name] = pred
    rows = []
    for t in self.targets:
        y = A[f"{t}_{tree_cfg['eval_var']}"]
        m = np.isfinite(pred[t])
        rows.append(dict(name=name, group=group, target=t, key=key, train_windows=int(np.mean(n_tr)),
                         seconds=round(time.time() - t0, 1), **score(t, y[m], pred[t][m])))
    new = pd.DataFrame(rows)
    if len(self.results):
        self.results = self.results[self.results["name"] != name]
    self.results = pd.concat([self.results, new], ignore_index=True)
    self.results.to_csv(self.csv, index=False)
    return new, regions


def _cnn_final_test(self, cnn_name, base_label, blend_w, regions=None, trees_label="best trees",
                    force=False):
    """Once: the CNN trained on ALL training patients and scored on the test
    patients, alone and blended with your step-5 model (weight from the
    cross-validation); with regions={n_regions, width, tree_cfg}, also the
    trees with region features. Your step-5 numbers are shown beside them."""
    import pandas as pd
    A = self.A
    n_tr_p = len(np.unique(A["caseid"][~A["test"]]))
    n_te_p = len(np.unique(A["caseid"][A["test"]]))
    path = os.path.join(self.out, f"cnn_test_{n_tr_p}train_{n_te_p}test.csv")
    if os.path.exists(path) and not force:
        print("The CNN test was already run; showing the saved results.")
        return pd.read_csv(path)
    self.load_test_pred()
    if base_label not in self.test_pred:
        raise RuntimeError(f"no step-5 test predictions for '{base_label}': run step 5 first")
    cfg = self.cfgs[cnn_name]
    all_train = np.unique(A["caseid"][~A["test"]])
    test_p = np.unique(A["caseid"][A["test"]])
    tr, te = train_rows(A, cfg, all_train), eval_rows(A, cfg, test_p)
    t0 = time.time()
    b = cnn_fit(A, cfg, tr, seed=99)
    cnn_save(b, os.path.join(self.out, "cnn", f"{cnn_name}_all_training.pt"))
    print(f"  CNN trained on all {len(all_train)} training patients ({len(tr)} windows): "
          f"{time.time() - t0:.0f} s")
    P_cnn = cnn_predict(A, cfg, b, te)
    preds = {f"step 5: {base_label}": {t: self.test_pred[base_label][t][te] for t in self.targets},
             "CNN": P_cnn,
             f"{base_label} + CNN": {t: blend_w[t] * P_cnn[t] + (1 - blend_w[t]) * self.test_pred[base_label][t][te]
                                     for t in self.targets}}
    if regions:
        tc = regions["tree_cfg"]
        trt, tet = train_rows(A, tc, all_train), eval_rows(A, tc, test_p)
        imp = _importance(b, A, cfg, trt, self.targets, tc["train_var"], regions.get("n_sample", 3000), 99)
        reg = choose_regions(imp, regions["n_regions"], regions["width"])
        Pr = _hgb_with_extra(A, tc, trt, tet, self.targets,
                             region_features(A[f"T_{tc['train_var']}"][trt], reg),
                             region_features(A[f"T_{tc['eval_var']}"][tet], reg))
        if trees_label in self.test_pred:
            preds[f"step 5: {trees_label}"] = {t: self.test_pred[trees_label][t][tet] for t in self.targets}
        preds["trees + CNN regions"] = Pr
        print(f"  regions (fraction of the beat): {[(round(s / 128 * 0.8, 2), round(e / 128 * 0.8, 2)) for s, e in reg]}")
    rows = []
    for label, P in preds.items():
        rr = tet if label in ("trees + CNN regions", f"step 5: {trees_label}") and regions else te
        for t in self.targets:
            y = A[f"{t}_{cfg['eval_var']}"][rr]
            s = score(t, y, P[t])
            for r in pt.range_errors(t, y, P[t]):
                s[f"MAE {r['range']}"] = r["MAE"]
            rows.append(dict(model=label, target=t, test_patients=len(test_p), **s))
    res = pd.DataFrame(rows)
    res.to_csv(path, index=False)
    np.savez_compressed(path.replace(".csv", "_pred.npz"),
                        **{f"{lab_}||{t}": np.asarray(v[t]) for lab_, v in preds.items() for t in v})
    return res


Lab.cnn_cv = _cnn_cv
Lab.region_cv = _region_cv
Lab.cnn_final_test = _cnn_final_test


# ============================================================ step 9: a practical calibration
# A calibration session of at most 10 minutes, as a person could do at home:
# the clip records for a few minutes while they take one to five cuff
# readings. VitalDB has a reading every minute, so a session that starts at
# the middle reading (as in step 7) is simulated by the readings of the next
# 5 or 10 minutes. Every design is scored on the SAME readings: all of the
# patient's readings outside that 10-minute block.
#
# The "cuff" here is the arterial line, which is exact. A home cuff is not,
# so every design is also scored with a random error added to each cuff
# reading (HOME_CUFF_SD; ISO 81060-2 lets a validated cuff have an SD of up to
# 8 mmHg against the reference). The truth stays the arterial line.
CUFF_SESSIONS = {   # name: (minutes the clip records, cuff readings at these minutes, how they are used)
    "1 reading (as now)": (0, [0], "pooled"),
    "5 min, 1 cuff, clip averaged": (5, [2], "pooled"),
    "5 min, 3 cuffs, per reading": (5, [0, 2, 4], "per reading"),
    "5 min, 3 cuffs, pooled": (5, [0, 2, 4], "pooled"),
    "10 min, 5 cuffs, pooled": (10, [0, 2, 4, 6, 8], "pooled"),
}
SESSION_SPAN_MIN = 10


def _nanmean0(X, axis=0):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(X, axis=axis)


def _cuff_errors(n, sd, seed):
    """A home cuff's error for every reading (n, 3: SBP, DBP, MAP)."""
    if not sd or (sd[0] == 0 and sd[1] == 0):
        return np.zeros((n, 3))
    rng = np.random.default_rng(seed)
    es, ed = rng.normal(0, sd[0], n), rng.normal(0, sd[1], n)
    return np.column_stack([es, ed, (es + 2 * ed) / 3.0])


def _batch_estimates(A, v, cal, state, tracker, cf, jobs, err, targets):
    """Calibrated estimates for several references at once. jobs: list of
    (rows to estimate, the clip's readings, the cuff readings). The clip's
    features are averaged, the cuff values (+ err) are averaged; then the
    step-7 strategy. Returns a list of {target: estimate}."""
    cuffs = [(_cuff(A, v, cw) + err[cw]).mean(axis=0) for (_, _, cw) in jobs]
    use_trk = cal["strategy"] in ("delta", "mix")
    if use_trk:
        Xs = []
        for (o, ppg, cw), cuff in zip(jobs, cuffs):
            parts = [state[v][o] - _nanmean0(state[v][ppg]), state[v][o], A["D"][o]]
            if cal["with_cal_bp"]:
                parts.append(np.repeat(cuff[None, :], len(o), axis=0))
            Xs.append(np.column_stack(parts))
        X = np.vstack(Xs)
        cuts = np.cumsum([len(x) for x in Xs])[:-1]
    out = [dict() for _ in jobs]
    for t in targets:
        k = pm.TARGETS.index(t)
        dl_all = np.split(tracker[t].predict(X), cuts) if use_trk else None
        for i, ((o, ppg, cw), cuff) in enumerate(zip(jobs, cuffs)):
            base = float(cuff[k])
            if cal["strategy"] == "constant":
                out[i][t] = np.full(len(o), base)
                continue
            off = base + cf[t][o] - float(np.nanmean(cf[t][ppg])) if cf is not None else None
            if cal["strategy"] == "offset":
                out[i][t] = off
                continue
            dl = base + dl_all[i]
            out[i][t] = dl if cal["strategy"] == "delta" else 0.5 * (dl + off)
    return out


def _design_estimates(A, v, cal, state, tracker, cf, plans_all, d_name, comb, err, targets):
    """One design for all patients: {target: estimates of all scored rows}."""
    jobs, owner = [], []
    for i, (plans, o, _) in enumerate(plans_all):
        ppg, cw = plans[d_name]
        if comb == "per reading" and len(cw) > 1:
            for c in cw:
                jobs.append((o, np.array([c]), np.array([c])))
                owner.append(i)
        else:
            jobs.append((o, ppg, cw))
            owner.append(i)
    est = _batch_estimates(A, v, cal, state, tracker, cf, jobs, err, targets)
    out = {}
    for t in targets:
        per = [[] for _ in plans_all]
        for j, i in enumerate(owner):
            per[i].append(est[j][t])
        out[t] = np.concatenate([np.mean(x, axis=0) for x in per])
    return out


def _session_plan(idx, t, designs, span_min=SESSION_SPAN_MIN):
    """One patient (readings idx sorted by time t): the session starts at the
    middle reading. Returns ({design: (clip rows, cuff rows)}, scored rows,
    start time) or None when a design cannot be built (gaps)."""
    m = len(idx) // 2
    ts = t[m]
    plans = {}
    for name, (W, cuffs, _) in designs.items():
        if W <= 0:
            plans[name] = (idx[[m]], idx[[m]])
            continue
        blk = (t >= ts) & (t < ts + W * 60)
        ppg, tb = idx[blk], t[blk]
        cw = []
        for c in cuffs:
            j = int(np.argmin(np.abs(tb - (ts + c * 60)))) if len(tb) else -1
            if j < 0 or abs(tb[j] - (ts + c * 60)) > 60 or ppg[j] in cw:
                return None
            cw.append(ppg[j])
        plans[name] = (ppg, np.array(cw))
    scored = (t < ts) | (t >= ts + span_min * 60)
    if not scored.any():
        return None
    return plans, idx[scored], ts


def _session_eval(A, cfg, cal, state, trackers, cf, rows, designs, errs, targets):
    """Every (tracker, cuff, design) for the patients of `rows`, plus the cuff
    values alone. errs: {cuff label: [error matrices, one per random draw]}.
    Returns ({combo: [ {t: estimates} per draw ]}, scored rows, minutes from
    the session start, true change since the first cuff reading, patients
    used, patients skipped)."""
    v = cfg["eval_var"]
    g_all, t0 = A["caseid"], A["t0_s"]
    plans_all, skipped = [], 0
    for g in np.unique(g_all[rows]):
        idx = rows[g_all[rows] == g]
        idx = idx[np.argsort(t0[idx], kind="stable")]
        p = _session_plan(idx, t0[idx], designs) if len(idx) >= 3 else None
        if p is None:
            skipped += 1
        else:
            plans_all.append(p)
    if not plans_all:
        return {}, np.array([], int), np.array([]), {t: np.array([]) for t in targets}, 0, skipped
    o_all = np.concatenate([p[1] for p in plans_all])
    dt = np.concatenate([np.abs(t0[p[1]] - p[2]) / 60.0 for p in plans_all])
    first = next(iter(designs))
    dchg = {t: np.concatenate([np.abs(A[f"{t}_{v}"][p[1]] - A[f"{t}_{v}"][p[0][first][1][0]])
                               for p in plans_all]) for t in targets}
    res = {}
    const = {"strategy": "constant"}
    for cuff_lab, mats in errs.items():
        for err in mats:
            for tr_lab, trk in trackers.items():
                for d_name, (_, _, comb) in designs.items():
                    res.setdefault((tr_lab, cuff_lab, d_name), []).append(
                        _design_estimates(A, v, cal, state, trk, cf, plans_all, d_name, comb, err, targets))
            for d_name in designs:          # the design's cuff values alone, averaged
                res.setdefault(("cuff only", cuff_lab, d_name), []).append(
                    _design_estimates(A, v, const, state, None, None, plans_all, d_name, "pooled", err, targets))
    return res, o_all, dt, dchg, len(plans_all), skipped


def _tracker_cached(lab, cfg, cal, state, tr, fold, seed):
    """fit_tracker, saved in exp_results/cal9/ so that a re-run does not refit."""
    import hashlib
    import joblib
    d = os.path.join(lab.out, "cal9")
    os.makedirs(d, exist_ok=True)
    key = json.dumps({"cfg": cfg, "cal": cal, "fold": fold, "patients": len(lab.patients),
                      "folds": lab.folds, "targets": lab.targets, "seed": seed,
                      "code": str(lab.A.get("code_id", ""))}, sort_keys=True)
    path = os.path.join(d, f"tracker_{hashlib.md5(key.encode()).hexdigest()[:12]}.joblib")
    if os.path.exists(path):
        try:
            obj = joblib.load(path)
            if obj.get("key") == key:
                return obj["model"]
        except Exception:
            pass
    t_fit = time.time()
    model = fit_tracker(lab.A, cfg, cal, state, tr, lab.targets, seed=seed)
    joblib.dump({"key": key, "model": model}, path)
    kind = "trained with cuff error" if cal.get("train_noise") else "standard"
    print(f"    tracker ({kind}, {fold}) fitted: {time.time() - t_fit:.0f} s")
    return model


def _session_rows(res, o_all, dt, dchg, A, cfg, targets, extra):
    """Score every combination (random draws pooled) into a long table."""
    import pandas as pd
    v = cfg["eval_var"]
    out = []
    for (tr_lab, cuff_lab, d_name), draws in res.items():
        for t in targets:
            y = np.tile(A[f"{t}_{v}"][o_all], len(draws))
            p = np.concatenate([d[t] for d in draws])
            s = cal_score(t, y, p, np.tile(dt, len(draws)), np.tile(dchg[t], len(draws)))
            s["n"] = int(len(o_all))
            out.append(dict(tracker=tr_lab, cuff=cuff_lab, design=d_name, target=t, **extra, **s))
    return pd.DataFrame(out)


def _home_label(sd):
    return f"home cuff (SD {sd[0]:g}/{sd[1]:g})"


def _cuff_sets(n, home_sd, draws, seed):
    return {"exact (arterial line)": [_cuff_errors(n, None, 0)],
            _home_label(home_sd): [_cuff_errors(n, home_sd, seed + i) for i in range(draws)]}


def _session_cv(self, cfg, cal, cf_name, designs=None, home_sd=(6, 4), draws=3, noise_trained=True,
                seed=0):
    """Cross-validated (same folds) scores of every session design, with the
    exact and a home cuff, for the step-7 tracker and (noise_trained) one
    trained with home-cuff errors. Cached in exp_results/cal9_sessions.csv."""
    import pandas as pd
    designs = designs or CUFF_SESSIONS
    key = json.dumps({"v": "cal9 2", "cfg": cfg, "cal": cal, "cf": cf_name, "designs": designs, "sd": list(home_sd),
                      "draws": draws, "noise_trained": noise_trained, "seed": seed,
                      "patients": len(self.patients), "folds": self.folds, "targets": self.targets},
                     sort_keys=True)
    path = os.path.join(self.out, "cal9_sessions.csv")
    if os.path.exists(path):
        old = pd.read_csv(path)
        if len(old) and (old["key"] == key).all():
            return old
    A, t_start = self.A, time.time()
    cf = self.oof[cf_name] if cal["strategy"] in ("offset", "mix") else None
    errs = _cuff_sets(len(A["caseid"]), home_sd, draws, seed)
    parts, used, skipped = [], 0, 0
    for k in range(self.folds):
        tr_p = self.patients[[self.fold_of[int(c)] != k for c in self.patients]]
        te_p = self.patients[[self.fold_of[int(c)] == k for c in self.patients]]
        tr = np.flatnonzero(_usable(A, cfg["train_var"]) & np.isin(A["caseid"], tr_p))
        te = eval_rows(A, cfg, te_p)
        state = _state_all(A, cfg, tr)
        trackers = {"standard": None}
        if cal["strategy"] in ("delta", "mix"):
            trackers["standard"] = _tracker_cached(self, cfg, cal, state, tr, f"fold {k + 1}", k)
            if noise_trained:
                trackers["trained with cuff error"] = _tracker_cached(
                    self, cfg, dict(cal, train_noise=list(home_sd)), state, tr, f"fold {k + 1}", k)
        res, o_all, dt, dchg, u, s_ = _session_eval(A, cfg, cal, state, trackers, cf, te, designs, errs,
                                                    self.targets)
        used, skipped = used + u, skipped + s_
        parts.append((res, o_all, dt, dchg))
        print(f"    fold {k + 1}/{self.folds}: {u} patients ({s_} skipped: gaps in the 10 minutes), "
              f"{time.time() - t_start:.0f} s")
    res = {}
    for r, _, _, _ in parts:
        for c, draws_ in r.items():
            res.setdefault(c, []).append(draws_)
    res = {c: [{t: np.concatenate([fold[i][t] for fold in lst]) for t in self.targets}
               for i in range(len(lst[0]))] for c, lst in res.items()}
    o_all = np.concatenate([p[1] for p in parts])
    dt = np.concatenate([p[2] for p in parts])
    dchg = {t: np.concatenate([p[3][t] for p in parts]) for t in self.targets}
    df = _session_rows(res, o_all, dt, dchg, A, cfg, self.targets, {"patients": used, "skipped": skipped})
    df["key"] = key
    df.to_csv(path, index=False)
    return df


def session_table(df, t, col="MAE"):
    """Designs (rows) x cuff and tracker (columns), one target, with the cuff
    values alone (averaged over the design's cuff readings) beside them."""
    import pandas as pd
    d = df[df["target"] == t]
    model = d[d["tracker"] != "cuff only"]
    order = list(dict.fromkeys(model["design"]))
    w = model.pivot_table(index="design", columns=["cuff", "tracker"], values=col, sort=False).reindex(order)
    only = d[d["tracker"] == "cuff only"]
    for cuff in dict.fromkeys(only["cuff"]):
        vals = {}
        for des in order:
            m = only[(only["cuff"] == cuff) & (only["design"] == des)][col]
            vals[des] = float(m.iloc[0]) if len(m) else np.nan
        w[(cuff, "cuff values alone")] = pd.Series(vals)
    w = w[sorted(w.columns, key=lambda c: (list(dict.fromkeys(d["cuff"])).index(c[0]), c[1] == "cuff values alone"))]
    w.columns = pd.MultiIndex.from_tuples(w.columns, names=["cuff", "tracker"])
    return w.round(2)


def _session_test(self, cfg, cal, cf_label, designs, home_sd=(6, 4), draws=3,
                  trackers_used=("standard",), seed=0, force=False):
    """Once: trackers fitted on ALL training patients; the chosen designs
    scored on the held-out test patients, with the exact and a home cuff."""
    import pandas as pd
    A = self.A
    n_tr_p = len(np.unique(A["caseid"][~A["test"]]))
    n_te_p = len(np.unique(A["caseid"][A["test"]]))
    path = os.path.join(self.out, f"cal9_test_{n_tr_p}train_{n_te_p}test.csv")
    if os.path.exists(path) and not force:
        print("The step-9 test was already run; showing the saved results.")
        return pd.read_csv(path)
    self.load_test_pred()
    cf = None
    if cal["strategy"] in ("offset", "mix"):
        if cf_label not in self.test_pred:
            raise RuntimeError(f"no step-5 test predictions for '{cf_label}': run step 5 first")
        cf = self.test_pred[cf_label]
    all_train = np.unique(A["caseid"][~A["test"]])
    test_p = np.unique(A["caseid"][A["test"]])
    tr = np.flatnonzero(_usable(A, cfg["train_var"]) & np.isin(A["caseid"], all_train))
    te = eval_rows(A, cfg, test_p)
    state = _state_all(A, cfg, tr)
    trackers = {"standard": None}
    if cal["strategy"] in ("delta", "mix"):
        trackers = {}
        for kind in trackers_used:
            c_ = dict(cal, train_noise=list(home_sd)) if kind != "standard" else cal
            trackers[kind] = _tracker_cached(self, cfg, c_, state, tr, "all training", 99)
    errs = _cuff_sets(len(A["caseid"]), home_sd, draws, 1000 + seed)
    res, o_all, dt, dchg, used, skipped = _session_eval(A, cfg, cal, state, trackers, cf, te, designs, errs,
                                                        self.targets)
    df = _session_rows(res, o_all, dt, dchg, A, cfg, self.targets,
                       {"test_patients": used, "skipped": skipped})
    df.to_csv(path, index=False)
    return df


# ---------- when to ask for a new cuff reading
RECAL_POLICIES = {
    "never": [None],
    "every T minutes": [15, 30, 60, 120],
    "waveform drift": [0.8, 0.9, 0.95, 0.98],      # thresholds = these quantiles of the drift (no BP used)
    "predicted change": [15, 20, 25, 30],          # mmHg of predicted SBP change since the session
}


def _robust_scale(X):
    q1, q3 = np.nanpercentile(X, 25, axis=0), np.nanpercentile(X, 75, axis=0)
    sc = q3 - q1
    return np.where(np.isfinite(sc) & (sc > 1e-9), sc, 1.0)


def _recal_cv(self, cfg, cal, cf_name, design="5 min, 3 cuffs, pooled", home_sd=(6, 4), policies=None,
              tracker_kind="standard", chunk=20, seed=0):
    """Monitoring forward in time after a calibration session at the middle
    reading: when should the device ask for a new session? Policies: never;
    every T minutes; when the waveform has drifted from the session's (RMS of
    the features' robust z-differences, above a quantile of its distribution
    after the first session: no BP used); when the tracker's predicted SBP
    change since the session exceeds h mmHg. Each new session uses `design`
    with home-cuff errors and starts at the reading after the one that
    triggered it; readings during a session are not scored. Everything is
    computed in rounds, with one batched prediction per round.
    Returns (policy table, table of the error by drift under one calibration)."""
    import pandas as pd
    policies = policies or RECAL_POLICIES
    W, cuffs, comb = CUFF_SESSIONS[design]
    cal_t = dict(cal, train_noise=list(home_sd)) if tracker_kind != "standard" else cal
    key = json.dumps({"v": "cal9 2", "cfg": cfg, "cal": cal_t, "cf": cf_name, "design": design, "sd": list(home_sd),
                      "policies": policies, "seed": seed, "patients": len(self.patients),
                      "folds": self.folds, "targets": self.targets}, sort_keys=True)
    path, path_d = os.path.join(self.out, "cal9_recal.csv"), os.path.join(self.out, "cal9_recal_drift.csv")
    if os.path.exists(path) and os.path.exists(path_d):
        old = pd.read_csv(path)
        if len(old) and (old["key"] == key).all():
            return old, pd.read_csv(path_d)
    A, v, t0 = self.A, cfg["eval_var"], self.A["t0_s"]
    cf = self.oof[cf_name] if cal["strategy"] in ("offset", "mix") else None
    err = _cuff_errors(len(A["caseid"]), home_sd, seed + 500)
    tg = self.targets
    pol_list = [(fam, sv) for fam, settings in policies.items() for sv in settings]
    acc = {pk: {"y": {tt: [] for tt in tg}, "p": {tt: [] for tt in tg}, "sessions": 0, "hours": 0.0}
           for pk in pol_list}
    never_rows = []           # (drift, |error| per target, |cuff-only error| per target)
    t_start = time.time()
    for k in range(self.folds):
        tr_p = self.patients[[self.fold_of[int(c)] != k for c in self.patients]]
        te_p = self.patients[[self.fold_of[int(c)] == k for c in self.patients]]
        tr = np.flatnonzero(_usable(A, cfg["train_var"]) & np.isin(A["caseid"], tr_p))
        te = eval_rows(A, cfg, te_p)
        state = _state_all(A, cfg, tr)
        scale = _robust_scale(state[v][tr])
        trk = (_tracker_cached(self, cfg, cal_t, state, tr, f"fold {k + 1}", k)
               if cal["strategy"] in ("delta", "mix") else None)
        pats = []
        for g in np.unique(A["caseid"][te]):
            idx = te[A["caseid"][te] == g]
            idx = idx[np.argsort(t0[idx], kind="stable")]
            if len(idx) >= 4:
                pats.append(idx)
        memo = {}

        def new_ref(i, p):
            """Session of patient i starting at position p (no prediction yet)."""
            idx = pats[i]
            t = t0[idx]
            e = max(int(np.searchsorted(t, t[p] + W * 60 - 1e-6, side="left")) if W > 0 else p + 1, p + 1)
            ppg, tb = idx[p:e], t[p:e]
            cw = []
            for c in cuffs:
                r = idx[p + int(np.argmin(np.abs(tb - (t[p] + c * 60))))]
                if r not in cw:
                    cw.append(r)
            cw = np.array(cw)
            o = idx[e:]
            cuff = (_cuff(A, v, cw) + err[cw]).mean(axis=0)
            z = (state[v][o] - _nanmean0(state[v][ppg])) / scale if len(o) else np.zeros((0, 1))
            drift = np.sqrt(_nanmean0(z ** 2, axis=1)) if len(o) else np.zeros(0)
            return {"e": e, "o": o, "ppg": ppg, "cw": cw, "cuff": cuff, "drift": drift, "n": 0,
                    "est": {tt: np.zeros(0) for tt in tg}}

        def extend(keys):
            """Predict the next `chunk` readings of every reference in keys, batched."""
            jobs, owners = [], []
            for kk in keys:
                r = memo[kk]
                o = r["o"][r["n"]:r["n"] + chunk]
                if comb == "per reading" and len(r["cw"]) > 1:
                    for c in r["cw"]:
                        jobs.append((o, np.array([c]), np.array([c])))
                        owners.append(kk)
                else:
                    jobs.append((o, r["ppg"], r["cw"]))
                    owners.append(kk)
            if not jobs:
                return
            est = _batch_estimates(A, v, cal, state, trk, cf, jobs, err, tg)
            got = {}
            for j, kk in enumerate(owners):
                got.setdefault(kk, []).append(est[j])
            for kk, lst in got.items():
                r = memo[kk]
                for tt in tg:
                    r["est"][tt] = np.r_[r["est"][tt], np.mean([q[tt] for q in lst], axis=0)]
                r["n"] = len(r["est"][tg[0]])

        # drift thresholds from the readings after the first session (no BP used)
        for i, idx in enumerate(pats):
            memo[(i, len(idx) // 2)] = new_ref(i, len(idx) // 2)
        dvals = np.concatenate([memo[(i, len(idx) // 2)]["drift"] for i, idx in enumerate(pats)] or [[np.nan]])
        thr = {(fam, sv): (float(np.nanquantile(dvals, sv)) if fam == "waveform drift" else sv)
               for fam, sv in pol_list}
        # one walker per (policy, patient)
        walk = []
        for pk in pol_list:
            for i, idx in enumerate(pats):
                r = memo[(i, len(idx) // 2)]
                if not len(r["o"]):
                    continue
                acc[pk]["hours"] += (t0[idx[-1]] - t0[idx[r["e"]]]) / 3600.0
                walk.append({"pk": pk, "i": i, "p": len(idx) // 2, "cur": 0})
        while walk:
            need = set()
            for w in walk:
                kk = (w["i"], w["p"])
                if kk not in memo:
                    memo[kk] = new_ref(*kk)
                r = memo[kk]
                if w["cur"] >= r["n"] and r["n"] < len(r["o"]):
                    need.add(kk)
            extend(sorted(need))
            nxt = []
            for w in walk:
                r = memo[(w["i"], w["p"])]
                idx = pats[w["i"]]
                fam, _ = w["pk"]
                lo, hi = w["cur"], r["n"]
                o = r["o"][lo:hi]
                if fam == "never":
                    cand = np.array([], int)
                elif fam == "every T minutes":
                    cand = np.flatnonzero(t0[o] - t0[idx[w["p"]]] >= thr[w["pk"]] * 60)
                elif fam == "waveform drift":
                    cand = np.flatnonzero(r["drift"][lo:hi] > thr[w["pk"]])
                else:
                    cand = np.flatnonzero(np.abs(r["est"][tg[0]][lo:hi] - r["cuff"][pm.TARGETS.index(tg[0])])
                                          > thr[w["pk"]])
                j = int(cand[0]) if len(cand) else None
                last = (hi - lo) if j is None else j + 1
                a = acc[w["pk"]]
                for tt in tg:
                    a["y"][tt].append(A[f"{tt}_{v}"][o[:last]])
                    a["p"][tt].append(r["est"][tt][lo:lo + last])
                if fam == "never":
                    for q in range(last):
                        row = o[q]
                        never_rows.append([r["drift"][lo + q]]
                                          + [abs(r["est"][tt][lo + q] - A[f"{tt}_{v}"][row]) for tt in tg]
                                          + [abs(r["cuff"][pm.TARGETS.index(tt)] - A[f"{tt}_{v}"][row]) for tt in tg])
                if j is not None:
                    p_next = int(np.flatnonzero(idx == o[j])[0]) + 1
                    if p_next < len(idx) - 1:
                        a["sessions"] += 1
                        nxt.append(dict(w, p=p_next, cur=0))
                elif hi < len(r["o"]):
                    nxt.append(dict(w, cur=hi))
            walk = nxt
        print(f"    fold {k + 1}/{self.folds}: {len(pats)} patients, {time.time() - t_start:.0f} s")
    rows = []
    for (fam, sv), a in acc.items():
        row = {"policy": fam,
               "setting": ("-" if sv is None else f"{sv:g} quantile" if fam == "waveform drift"
                           else f"{sv:g} min" if fam == "every T minutes" else f"{sv:g} mmHg"),
               "new sessions per hour": a["sessions"] / max(a["hours"], 1e-9),
               "readings scored": int(sum(len(x) for x in a["y"][tg[0]]))}
        for tt in tg:
            y, pp = np.concatenate(a["y"][tt]), np.concatenate(a["p"][tt])
            row[f"MAE {tt.upper()}"] = float(np.mean(np.abs(pp - y)))
        rows.append(row)
    df = pd.DataFrame(rows)
    df["key"] = key
    D = np.array(never_rows, float)
    q = np.nanquantile(D[:, 0], [0, 0.25, 0.5, 0.75, 1.0])
    drows, nt = [], len(tg)
    names = ["1 (least)", "2", "3", "4 (most)"]
    for i in range(4):
        m = (D[:, 0] >= q[i]) & ((D[:, 0] < q[i + 1]) if i < 3 else (D[:, 0] <= q[i + 1]))
        r = {"waveform drift, quarter": names[i], "readings": int(m.sum())}
        for j, tt in enumerate(tg):
            r[f"model MAE {tt.upper()}"] = float(np.mean(D[m, 1 + j]))
            r[f"cuff only MAE {tt.upper()}"] = float(np.mean(D[m, 1 + nt + j]))
        drows.append(r)
    dd = pd.DataFrame(drows)
    df.to_csv(path, index=False)
    dd.to_csv(path_d, index=False)
    return df, dd


def recal_figure(df, targets=("sbp", "dbp"), path=None):
    import matplotlib.pyplot as plt
    cols = {"every T minutes": "#8c8c8c", "waveform drift": "#2166ac", "predicted change": "#d6604d"}
    fig, axes = plt.subplots(1, len(targets), figsize=(5.2 * len(targets), 3.8), squeeze=False)
    never = df[df["policy"] == "never"]
    for ax, t in zip(axes[0], targets):
        col_y = f"MAE {t.upper()}"
        for fam, col in cols.items():
            d = df[df["policy"] == fam].sort_values("new sessions per hour")
            x, y = d["new sessions per hour"].to_numpy(), d[col_y].to_numpy()
            if len(never):
                x, y = np.r_[0.0, x], np.r_[never[col_y].iloc[0], y]
            ax.plot(x, y, "o-", color=col, label=fam, lw=1.6, ms=4)
        ax.set_xlabel("new calibration sessions per hour of monitoring")
        ax.set_ylabel(f"{t.upper()} MAE (mmHg)")
        ax.set_title(f"{t.upper()}: error against how often you recalibrate")
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


# ---------- two quick checks on the extremes (no training)
def _oof_rows(lab, name):
    cfg = lab.cfgs[name]
    ev = lab.cfgs[cfg["blend"][0]]["eval_var"] if "blend" in cfg else cfg["eval_var"]
    rows = eval_rows(lab.A, {"eval_var": ev}, lab.patients)
    return rows[np.isfinite(lab.oof[name][lab.targets[0]][rows])], ev


def notch_check(lab, name):
    """Per true-BP range: how often the beat has no diastolic peak or no
    notch (those features are then blank), and the model's error with and
    without a diastolic peak (cross-validated predictions of `name`)."""
    import pandas as pd
    A = lab.A
    rows, v = _oof_rows(lab, name)
    S = A[f"S_{v}"][rows]
    no_peak = ~(S[:, pm.SHAPE_FEATURES.index("has_dia_peak")] > 0.5)
    no_notch = ~np.isfinite(S[:, pm.SHAPE_FEATURES.index("t_notch_ms")])
    out = []
    for t in lab.targets:
        y, p = A[f"{t}_{v}"][rows], lab.oof[name][t][rows]
        e = np.abs(p - y)
        for (lab_r, lo, hi) in pt.BP_RANGES[t]:
            m = (y >= lo) & (y < hi)
            if m.sum() < 50:
                continue
            out.append({"target": t.upper(), "range": lab_r, "windows": int(m.sum()),
                        "% no diastolic peak": 100 * float(no_peak[m].mean()),
                        "% no notch": 100 * float(no_notch[m].mean()),
                        "MAE with peak": float(e[m & ~no_peak].mean()) if (m & ~no_peak).sum() >= 50 else np.nan,
                        "MAE without peak": float(e[m & no_peak].mean()) if (m & no_peak).sum() >= 50 else np.nan})
    return pd.DataFrame(out)


def form_factor_check(lab, name, t="sbp"):
    """The arterial line's form factor (MAP - DBP) / (SBP - DBP) per true-BP
    range, and the model's error and bias in its lower, middle and upper
    thirds. A line that rings (under-damped) overshoots SBP, which gives a LOW
    form factor; if the worst errors at high SBP sit in the low third, part
    of that error may be the label rather than the model."""
    import pandas as pd
    A = lab.A
    rows, v = _oof_rows(lab, name)
    sbp, dbp, mp = (A[f"{k}_{v}"][rows] for k in ("sbp", "dbp", "map"))
    with np.errstate(invalid="ignore", divide="ignore"):
        ff = (mp - dbp) / (sbp - dbp)
    ok = np.isfinite(ff) & (sbp - dbp > 5)
    edges = np.nanquantile(ff[ok], [1 / 3, 2 / 3])
    y, p = A[f"{t}_{v}"][rows], lab.oof[name][t][rows]
    out = []
    for (lab_r, lo, hi) in pt.BP_RANGES[t]:
        m = ok & (y >= lo) & (y < hi)
        if m.sum() < 50:
            continue
        r = {"range": lab_r, "windows": int(m.sum()), "median form factor": float(np.median(ff[m]))}
        for nm, mb in (("low", ff < edges[0]), ("middle", (ff >= edges[0]) & (ff < edges[1])),
                       ("high", ff >= edges[1])):
            sel = m & mb
            r[f"% {nm}"] = 100 * float(sel.sum() / m.sum())
            r[f"MAE {nm}"] = float(np.mean(np.abs(p[sel] - y[sel]))) if sel.sum() >= 30 else np.nan
            r[f"bias {nm}"] = float(np.mean(p[sel] - y[sel])) if sel.sum() >= 30 else np.nan
        out.append(r)
    df = pd.DataFrame(out)
    df.attrs["edges"] = edges
    return df




# ============================================================ step 10: calibrating at different BP levels
# Does it help to capture the person's waveform (with a cuff reading) at a
# LOW, a MIDDLE and a HIGH blood pressure, instead of three readings at one
# level? Every design uses exactly 3 cuff readings; all are scored on the
# same readings of the same patients (everything more than 5 minutes away
# from any design's cuff readings, and outside the 15-minute window).
LEVEL_DESIGNS = {
    "one level: 3 cuffs in 5 min": "session",
    "spread in time: 25/50/75% of the recording": "time",
    "3 BP levels within 15 min (low/middle/high)": "window15",
    "3 BP levels over the whole recording (10th/50th/90th centile)": "range",
}
LEVEL_P = [0, 1, 2, 4, 8, np.inf]         # similarity weighting: weight = distance^-p (0 = plain average, inf = nearest)
LEVEL_LAM = [0, 25, 100, 400, np.inf]     # personal line: shrinkage of the person's slope towards 1 (inf = no slope)


def _level_plan(idx, t, y, guard_s=300, window_s=900):
    """One patient: positions of the 3 cuff readings for every design, and the
    positions scored (the same for all designs). None if any design cannot
    be built or too few readings would be scored."""
    n = len(idx)
    if n < 12:
        return None
    m = n // 2
    ts = t[m]
    plans = {}
    sess = np.flatnonzero((t >= ts) & (t < ts + 300))
    pick = []
    for c in (0, 120, 240):
        if not len(sess):
            return None
        j = sess[int(np.argmin(np.abs(t[sess] - (ts + c))))]
        if abs(t[j] - (ts + c)) > 60 or j in pick:
            return None
        pick.append(j)
    plans["session"] = pick
    tp = sorted({int(round(q * (n - 1))) for q in (0.25, 0.5, 0.75)})
    if len(tp) < 3:
        return None
    plans["time"] = tp
    win = np.flatnonzero((t >= ts) & (t < ts + window_s))
    if len(win) < 3:
        return None
    lo, hi = win[int(np.argmin(y[win]))], win[int(np.argmax(y[win]))]
    rest = [j for j in win if j not in (lo, hi)]
    if lo == hi or not rest:
        return None
    md = rest[int(np.argmin(np.abs(y[rest] - np.median(y[win]))))]
    plans["window15"] = [lo, md, hi]
    rng_pick = []
    for q in (10, 50, 90):
        target = np.percentile(y, q)
        for j in np.argsort(np.abs(y - target), kind="stable"):
            if j not in rng_pick:
                rng_pick.append(int(j))
                break
    plans["range"] = rng_pick
    excl = (t >= ts) & (t < ts + window_s)
    for ps in plans.values():
        for j in ps:
            excl |= np.abs(t - t[j]) <= guard_s
    keep = np.flatnonzero(~excl)
    if len(keep) < 5:
        return None
    return plans, keep


def _level_bins(t, y):
    """Index of each reading's true-BP range in ppg_train.BP_RANGES."""
    b = np.full(len(y), -1)
    for i, (_, lo, hi) in enumerate(pt.BP_RANGES[t]):
        b[(y >= lo) & (y < hi)] = i
    return b


def _level_methods():
    out = [("average", None)]
    out += [("similar waveform", p) for p in LEVEL_P if p != 0]
    out += [("personal line", lam) for lam in LEVEL_LAM]
    out += [("similar waveform + personal line", (p, lam)) for p in LEVEL_P for lam in LEVEL_LAM]
    return out


def _level_combine(E, Dm, cf_ref, cuff_ref, cf_now, method, setting):
    """E (3, n) per-reading tracker estimates, Dm (3, n) waveform distances,
    cf_ref (3,) calibration-free estimates at the cuff readings, cuff_ref (3,)
    cuff values, cf_now (n,). Returns the combined estimate (n,)."""
    def weighted(p):
        if p == 0:
            return E.mean(axis=0)
        if not np.isfinite(p):
            return E[np.argmin(Dm, axis=0), np.arange(E.shape[1])]
        w = np.maximum(Dm, 1e-3) ** (-p)
        return (w * E).sum(axis=0) / w.sum(axis=0)

    def line(lam):
        xb, yb = cf_ref.mean(), cuff_ref.mean()
        sxx = float(((cf_ref - xb) ** 2).sum())
        sxy = float(((cf_ref - xb) * (cuff_ref - yb)).sum())
        b = 1.0 if not np.isfinite(lam) else (sxy + lam) / (sxx + lam) if (sxx + lam) > 1e-9 else 1.0
        b = float(np.clip(b, 0.0, 3.0))
        return yb + b * (cf_now - xb)

    if method == "average":
        return weighted(0)
    if method == "similar waveform":
        return weighted(setting)
    if method == "personal line":
        return line(setting)
    return 0.5 * (weighted(setting[0]) + line(setting[1]))


def _level_eval(A, cfg, cal, state, scale, trk, cf, rows, errs, targets, acc, spread):
    """Add every (cuff, design, method, setting) of the patients of `rows`
    to the running sums in acc; record each design's BP spread."""
    v = cfg["eval_var"]
    g_all, t0 = A["caseid"], A["t0_s"]
    pats = []
    for g in np.unique(g_all[rows]):
        idx = rows[g_all[rows] == g]
        idx = idx[np.argsort(t0[idx], kind="stable")]
        pl = _level_plan(idx, t0[idx], A[f"sbp_{v}"][idx])
        if pl is not None:
            pats.append((idx, pl[0], pl[1]))
    methods = _level_methods()
    nb = {t: len(pt.BP_RANGES[t]) for t in targets}
    for idx, plans, keep in pats:
        for d_lab, d_key in LEVEL_DESIGNS.items():
            spread.setdefault(d_lab, []).append(float(np.ptp(A[f"sbp_{v}"][idx[plans[d_key]]])))
    for cuff_lab, mats in errs.items():
        for err in mats:
            # every distinct cuff reading of every patient: one tracker estimate each, batched
            jobs, owner = [], []
            for i, (idx, plans, keep) in enumerate(pats):
                o = idx[keep]
                for r in sorted({j for ps in plans.values() for j in ps}):
                    jobs.append((o, idx[[r]], idx[[r]]))
                    owner.append((i, r))
            if not jobs:
                continue
            est = _batch_estimates(A, v, cal, state, trk, cf, jobs, err, targets)
            per = {}
            for (i, r), e in zip(owner, est):
                per.setdefault(i, {})[r] = e
            for i, (idx, plans, keep) in enumerate(pats):
                o = idx[keep]
                for t in targets:
                    k = pm.TARGETS.index(t)
                    y = A[f"{t}_{v}"][o]
                    bins = _level_bins(t, y)
                    for d_lab, d_key in LEVEL_DESIGNS.items():
                        refs = plans[d_key]
                        E = np.vstack([per[i][r][t] for r in refs])
                        Dm = np.vstack([np.sqrt(_nanmean0(((state[v][o] - state[v][idx[r]]) / scale) ** 2, axis=1))
                                        for r in refs])
                        Dm = np.where(np.isfinite(Dm), Dm, 1e3)
                        cf_ref = np.array([cf[t][idx[r]] for r in refs])
                        cuff_ref = np.array([A[f"{t}_{v}"][idx[r]] + err[idx[r], k] for r in refs])
                        true_ref = np.array([A[f"{t}_{v}"][idx[r]] for r in refs])
                        inside = (y >= true_ref.min() - 5) & (y <= true_ref.max() + 5)
                        for meth, sett in methods:
                            p_ = _level_combine(E, Dm, cf_ref, cuff_ref, cf[t][o], meth, sett)
                            e = np.abs(p_ - y)
                            a = acc.setdefault((cuff_lab, d_lab, meth, str(sett), t),
                                               np.zeros((3, 3 + nb[t])))   # rows: sum|e|, n, sum e
                            for col, msk in [(0, np.ones(len(y), bool)), (1, inside), (2, ~inside)] + \
                                    [(3 + b_, bins == b_) for b_ in range(nb[t])]:
                                a[0, col] += e[msk].sum()
                                a[1, col] += msk.sum()
                                a[2, col] += (p_ - y)[msk].sum()
    return len(pats)


def _level_table(acc, targets):
    import pandas as pd
    rows = []
    for (cuff_lab, d_lab, meth, sett, t), a in acc.items():
        with np.errstate(invalid="ignore", divide="ignore"):
            mae = a[0] / a[1]
            bias = a[2] / a[1]
        rng = [mae[3 + b] for b in range(a.shape[1] - 3) if a[1, 3 + b] >= 50]
        rows.append({"cuff": cuff_lab, "design": d_lab, "method": meth, "setting": sett, "target": t,
                     "MAE": mae[0], "ME": bias[0], "balanced": float(np.mean(rng)) if rng else np.nan,
                     "MAE inside the calibrated range": mae[1], "MAE outside": mae[2],
                     "% inside": 100 * a[1, 1] / max(a[1, 0], 1), "n": int(a[1, 0])})
    return pd.DataFrame(rows)


def _read_levels_csv(path):
    """A saved step-10 table; 'None' settings stay the text 'None' (pandas would read them as missing)."""
    import pandas as pd
    df = pd.read_csv(path, dtype={"setting": str}, keep_default_na=False, na_values=[""])
    df["setting"] = df["setting"].fillna("None")
    return df


def _levels_cv(self, cfg, cal, cf_name, home_sd=(6, 4), draws=3, seed=0):
    """Cross-validated scores of every level design x combination method x
    setting, with an exact and a home cuff, using step 9's standard tracker
    (refitted only if not saved). Cached in exp_results/cal10_levels.csv."""
    import pandas as pd
    key = json.dumps({"v": "cal10 1", "cfg": cfg, "cal": cal, "cf": cf_name, "designs": LEVEL_DESIGNS,
                      "p": [str(x) for x in LEVEL_P], "lam": [str(x) for x in LEVEL_LAM], "sd": list(home_sd),
                      "draws": draws, "seed": seed, "patients": len(self.patients), "folds": self.folds,
                      "targets": self.targets}, sort_keys=True)
    path, path_s = os.path.join(self.out, "cal10_levels.csv"), os.path.join(self.out, "cal10_spread.csv")
    if os.path.exists(path) and os.path.exists(path_s):
        old = _read_levels_csv(path)
        if len(old) and (old["key"] == key).all():
            return old, pd.read_csv(path_s)
    if cal["strategy"] not in ("delta", "mix"):
        raise RuntimeError("step 10 needs a tracker (strategy delta or mix) from step 7")
    A, v, t_start = self.A, cfg["eval_var"], time.time()
    cf = self.oof[cf_name]
    errs = _cuff_sets(len(A["caseid"]), home_sd, draws, seed + 2000)
    acc, spread, used = {}, {}, 0
    for k in range(self.folds):
        tr_p = self.patients[[self.fold_of[int(c)] != k for c in self.patients]]
        te_p = self.patients[[self.fold_of[int(c)] == k for c in self.patients]]
        tr = np.flatnonzero(_usable(A, cfg["train_var"]) & np.isin(A["caseid"], tr_p))
        state = _state_all(A, cfg, tr)
        trk = _tracker_cached(self, cfg, cal, state, tr, f"fold {k + 1}", k)
        u = _level_eval(A, cfg, cal, state, _robust_scale(state[v][tr]), trk, cf, eval_rows(A, cfg, te_p),
                        errs, self.targets, acc, spread)
        used += u
        print(f"    fold {k + 1}/{self.folds}: {u} patients, {time.time() - t_start:.0f} s")
    if not used:
        print("    no patient has a recording long enough for step 10 (12+ readings, 15+ minutes to spare)")
        return pd.DataFrame(), pd.DataFrame()
    df = _level_table(acc, self.targets)
    df["patients"] = used
    df["key"] = key
    sp = pd.DataFrame([{"design": d, "SBP spread of the 3 cuff readings, median": float(np.median(x)),
                        "25th centile": float(np.percentile(x, 25)), "75th centile": float(np.percentile(x, 75))}
                       for d, x in spread.items()])
    df.to_csv(path, index=False)
    sp.to_csv(path_s, index=False)
    return df, sp


def level_choose(df, cuff, col="MAE"):
    """For every design and method: the setting with the lowest error
    (average of the targets) under `cuff`. Returns {(design, method): setting}."""
    d = df[df["cuff"] == cuff]
    g = d.groupby(["design", "method", "setting"], sort=False)[col].mean().reset_index()
    out = {}
    for (des, meth), grp in g.groupby(["design", "method"], sort=False):
        out[(des, meth)] = grp.loc[grp[col].idxmin(), "setting"]
    return out


def level_table(df, cuff, choice, t, col="MAE"):
    """Designs (rows) x methods (columns, each at its chosen setting)."""
    d = df[(df["cuff"] == cuff) & (df["target"] == t)]
    rows = {}
    for (des, meth), sett in choice.items():
        m = d[(d["design"] == des) & (d["method"] == meth) & (d["setting"] == sett)][col]
        rows.setdefault(des, {})[meth] = float(m.iloc[0]) if len(m) else np.nan
    import pandas as pd
    out = pd.DataFrame(rows).T
    return out.reindex(index=list(LEVEL_DESIGNS)).round(2)


def _levels_test(self, cfg, cal, cf_label, choice, home_sd=(6, 4), draws=3, seed=0, force=False):
    """Once: the standard tracker fitted on ALL training patients (step 9's,
    if saved); every design with 'average' and with each method at its
    cross-validated setting, on the held-out test patients."""
    import pandas as pd
    A, v = self.A, cfg["eval_var"]
    n_tr_p = len(np.unique(A["caseid"][~A["test"]]))
    n_te_p = len(np.unique(A["caseid"][A["test"]]))
    path = os.path.join(self.out, f"cal10_test_{n_tr_p}train_{n_te_p}test.csv")
    if os.path.exists(path) and not force:
        print("The step-10 test was already run; showing the saved results.")
        return _read_levels_csv(path)
    self.load_test_pred()
    if cf_label not in self.test_pred:
        raise RuntimeError(f"no step-5 test predictions for '{cf_label}': run step 5 first")
    cf = self.test_pred[cf_label]
    all_train = np.unique(A["caseid"][~A["test"]])
    test_p = np.unique(A["caseid"][A["test"]])
    tr = np.flatnonzero(_usable(A, cfg["train_var"]) & np.isin(A["caseid"], all_train))
    state = _state_all(A, cfg, tr)
    trk = _tracker_cached(self, cfg, cal, state, tr, "all training", 99)
    errs = _cuff_sets(len(A["caseid"]), home_sd, draws, seed + 3000)
    acc, spread = {}, {}
    used = _level_eval(A, cfg, cal, state, _robust_scale(state[v][tr]), trk, cf, eval_rows(A, cfg, test_p),
                       errs, self.targets, acc, spread)
    df = _level_table(acc, self.targets)
    keep = [(r.design, r.method) in choice and choice[(r.design, r.method)] == r.setting for r in df.itertuples()]
    df = df[keep].copy()
    df["test_patients"] = used
    df.to_csv(path, index=False)
    return df


Lab.session_cv = _session_cv
Lab.session_test = _session_test
Lab.recal_cv = _recal_cv


# ============================================================ step 11: patients with wide BP swings
# Patients are grouped by how far their SBP swung during the recording (10th
# to 90th centile of their readings). In every group, the same 3 cuff
# readings are placed at one level or at the patient's low/middle/high, at
# three widths, and all designs are scored on the same readings. Settings are
# chosen per group on the training patients, then used once on the test.
WIDE_DESIGNS = {
    "1 reading (middle)": ("single", None),
    "one level: 3 cuffs in 5 min": ("session", None),
    "low/middle/high: 10th/50th/90th centile": ("centile", (10, 50, 90)),
    "low/middle/high: 5th/50th/95th centile": ("centile", (5, 50, 95)),
    "lowest/middle/highest reading": ("centile", (0, 50, 100)),
}
WIDE_BANDS = [("all", 0, np.inf), ("< 25", 0, 25), ("25-40", 25, 40), ("40-55", 40, 55), (">= 55", 55, np.inf)]


# per-patient statistics kept for every combination (step 11)
WIDE_STATS = ["sum|e|", "n", "sum e", "sum|e| inside", "n inside", "sum e2", "n<=5", "n<=10", "n<=15",
              "near sum e", "near sum e2", "near n", "near sum|e|", "near n<=5", "near n<=10", "near n<=15"]
NEAR_MMHG = 10      # 'near': true BP within this of the calibration readings' mean (a resting-like test)


def _err_stats(e, inside, near):
    ae = np.abs(e)
    en, an = e[near], ae[near]
    return [ae.sum(), len(e), e.sum(), ae[inside].sum(), inside.sum(), (e ** 2).sum(),
            (ae <= 5).sum(), (ae <= 10).sum(), (ae <= 15).sum(),
            en.sum(), (en ** 2).sum(), near.sum(), an.sum(), (an <= 5).sum(), (an <= 10).sum(), (an <= 15).sum()]


def _wide_methods():
    return _level_methods() + [("cuff values alone", None)]


def _wide_plan(idx, t, y):
    """One patient: the cuff readings of every design, the readings scored
    (the same for all designs) and the patient's SBP swing (P90 - P10)."""
    n = len(idx)
    if n < 12:
        return None
    m = n // 2
    ts = t[m]
    sess = np.flatnonzero((t >= ts) & (t < ts + 300))
    pick = []
    for c in (0, 120, 240):
        if not len(sess):
            return None
        j = int(sess[int(np.argmin(np.abs(t[sess] - (ts + c))))])
        if abs(t[j] - (ts + c)) > 60 or j in pick:
            return None
        pick.append(j)
    plans = {}
    for name, (kind, cents) in WIDE_DESIGNS.items():
        if kind == "single":
            plans[name] = [m]
        elif kind == "session":
            plans[name] = pick
        else:
            got = []
            for q in cents:
                target = np.percentile(y, q)
                for j in np.argsort(np.abs(y - target), kind="stable"):
                    if int(j) not in got:
                        got.append(int(j))
                        break
            plans[name] = got
    excl = (t >= ts) & (t < ts + 300)
    for ps in plans.values():
        for j in ps:
            excl |= np.abs(t - t[j]) <= 300
    keep = np.flatnonzero(~excl)
    if len(keep) < 5:
        return None
    return plans, keep, float(np.percentile(y, 90) - np.percentile(y, 10))


def _wide_eval(A, cfg, cal, state, scale, trk, cf, rows, errs, targets):
    """Per patient: sums for every (cuff, design, method, setting, target):
    [sum |error|, n, sum error, sum |error| inside the calibrated range,
    n inside]. Also the calibration-free sums, the swings and case ids."""
    v = cfg["eval_var"]
    g_all, t0 = A["caseid"], A["t0_s"]
    pats = []
    for g in np.unique(g_all[rows]):
        idx = rows[g_all[rows] == g]
        idx = idx[np.argsort(t0[idx], kind="stable")]
        pl = _wide_plan(idx, t0[idx], A[f"sbp_{v}"][idx])
        if pl is not None:
            pats.append((g, idx) + pl)
    methods = _wide_methods()
    des = list(WIDE_DESIGNS)
    cuffs = list(errs)
    ns = len(WIDE_STATS)
    S = np.zeros((len(pats), len(cuffs), len(des), len(methods), len(targets), ns))
    CF = np.zeros((len(pats), len(targets), ns))
    for i, (g, idx, plans, keep, sw) in enumerate(pats):
        o = idx[keep]
        for ti, t in enumerate(targets):
            e = cf[t][o] - A[f"{t}_{v}"][o]
            CF[i, ti] = _err_stats(e, np.zeros(len(e), bool), np.zeros(len(e), bool))
    for ci, cuff_lab in enumerate(cuffs):
        for err in errs[cuff_lab]:
            jobs, owner = [], []
            for i, (g, idx, plans, keep, sw) in enumerate(pats):
                o = idx[keep]
                for r in sorted({j for ps in plans.values() for j in ps}):
                    jobs.append((o, idx[[r]], idx[[r]]))
                    owner.append((i, r))
            if not jobs:
                continue
            est = _batch_estimates(A, v, cal, state, trk, cf, jobs, err, targets)
            per = {}
            for (i, r), e in zip(owner, est):
                per.setdefault(i, {})[r] = e
            for i, (g, idx, plans, keep, sw) in enumerate(pats):
                o = idx[keep]
                dist = {}
                for r in per[i]:
                    d_ = np.sqrt(_nanmean0(((state[v][o] - state[v][idx[r]]) / scale) ** 2, axis=1))
                    dist[r] = np.where(np.isfinite(d_), d_, 1e3)
                for ti, t in enumerate(targets):
                    k = pm.TARGETS.index(t)
                    y = A[f"{t}_{v}"][o]
                    for di, d_lab in enumerate(des):
                        refs = plans[d_lab]
                        E = np.vstack([per[i][r][t] for r in refs])
                        Dm = np.vstack([dist[r] for r in refs])
                        cf_ref = np.array([cf[t][idx[r]] for r in refs])
                        cuff_ref = np.array([A[f"{t}_{v}"][idx[r]] + err[idx[r], k] for r in refs])
                        true_ref = np.array([A[f"{t}_{v}"][idx[r]] for r in refs])
                        inside = (y >= true_ref.min() - 5) & (y <= true_ref.max() + 5)
                        near = np.abs(y - true_ref.mean()) <= NEAR_MMHG
                        for mi, (meth, sett) in enumerate(methods):
                            if meth == "cuff values alone":
                                p_ = np.full(len(y), cuff_ref.mean())
                            else:
                                p_ = _level_combine(E, Dm, cf_ref, cuff_ref, cf[t][o], meth, sett)
                            S[i, ci, di, mi, ti] += _err_stats(p_ - y, inside, near)
    return {"S": S, "CF": CF, "spread": np.array([p[4] for p in pats]), "caseid": np.array([p[0] for p in pats]),
            "cuffs": cuffs, "designs": des, "methods": [f"{m}|{s}" for m, s in methods], "targets": list(targets)}


def _wide_concat(parts):
    out = dict(parts[0])
    for k in ("S", "CF", "spread", "caseid"):
        out[k] = np.concatenate([p[k] for p in parts])
    return out


def _wide_save(W, path, key):
    np.savez_compressed(path, S=W["S"].astype(np.float32), CF=W["CF"], spread=W["spread"], caseid=W["caseid"],
                        meta=np.array(json.dumps({k: W[k] for k in ("cuffs", "designs", "methods", "targets")})),
                        key=np.array(key))


def _wide_load(path, key=None):
    d = np.load(path, allow_pickle=False)
    if key is not None and str(d["key"]) != key:
        return None
    W = {k: d[k] for k in ("S", "CF", "spread", "caseid")}
    W["S"] = W["S"].astype(np.float64)
    W.update(json.loads(str(d["meta"])))
    return W


def _wide_cv(self, cfg, cal, cf_name, home_sd=(6, 4), draws=3, seed=0):
    """Cross-validated per-patient sums for step 11 (cached in exp_results/cal11_wide_cv.npz)."""
    key = json.dumps({"v": "cal11 2", "cfg": cfg, "cal": cal, "cf": cf_name, "designs": WIDE_DESIGNS,
                      "p": [str(x) for x in LEVEL_P], "lam": [str(x) for x in LEVEL_LAM], "sd": list(home_sd),
                      "draws": draws, "seed": seed, "patients": len(self.patients), "folds": self.folds,
                      "targets": self.targets}, sort_keys=True, default=str)
    path = os.path.join(self.out, "cal11_wide_cv.npz")
    if os.path.exists(path):
        W = _wide_load(path, key)
        if W is not None:
            return W
    if cal["strategy"] not in ("delta", "mix"):
        raise RuntimeError("step 11 needs a tracker (strategy delta or mix) from step 7")
    A, v, t_start = self.A, cfg["eval_var"], time.time()
    cf = self.oof[cf_name]
    errs = _cuff_sets(len(A["caseid"]), home_sd, draws, seed + 4000)
    parts = []
    for k in range(self.folds):
        tr_p = self.patients[[self.fold_of[int(c)] != k for c in self.patients]]
        te_p = self.patients[[self.fold_of[int(c)] == k for c in self.patients]]
        tr = np.flatnonzero(_usable(A, cfg["train_var"]) & np.isin(A["caseid"], tr_p))
        state = _state_all(A, cfg, tr)
        trk = _tracker_cached(self, cfg, cal, state, tr, f"fold {k + 1}", k)
        W = _wide_eval(A, cfg, cal, state, _robust_scale(state[v][tr]), trk, cf, eval_rows(A, cfg, te_p), errs,
                       self.targets)
        parts.append(W)
        print(f"    fold {k + 1}/{self.folds}: {len(W['spread'])} patients, {time.time() - t_start:.0f} s")
    W = _wide_concat(parts)
    _wide_save(W, path, key)
    return W


def _wide_test(self, cfg, cal, cf_label, home_sd=(6, 4), draws=3, seed=0, force=False):
    """Once: the same on the held-out test patients, with the tracker fitted
    on all training patients (step 9's, if saved)."""
    A, v = self.A, cfg["eval_var"]
    n_tr_p = len(np.unique(A["caseid"][~A["test"]]))
    n_te_p = len(np.unique(A["caseid"][A["test"]]))
    path = os.path.join(self.out, f"cal11_wide_test_v2_{n_tr_p}train_{n_te_p}test.npz")
    path_v1 = os.path.join(self.out, f"cal11_wide_test_{n_tr_p}train_{n_te_p}test.npz")
    if os.path.exists(path) and not force:
        print("The step-11 test was already run; showing the saved results.")
        return _wide_load(path)
    self.load_test_pred()
    if cf_label not in self.test_pred:
        raise RuntimeError(f"no step-5 test predictions for '{cf_label}': run step 5 first")
    cf = self.test_pred[cf_label]
    all_train = np.unique(A["caseid"][~A["test"]])
    test_p = np.unique(A["caseid"][A["test"]])
    tr = np.flatnonzero(_usable(A, cfg["train_var"]) & np.isin(A["caseid"], all_train))
    state = _state_all(A, cfg, tr)
    trk = _tracker_cached(self, cfg, cal, state, tr, "all training", 99)
    errs = _cuff_sets(len(A["caseid"]), home_sd, draws, seed + 5000)
    W = _wide_eval(A, cfg, cal, state, _robust_scale(state[v][tr]), trk, cf, eval_rows(A, cfg, test_p), errs,
                   self.targets)
    if os.path.exists(path_v1):
        # the first test run kept fewer statistics; the predictions must be the same
        old = _wide_load(path_v1)
        same = old["S"].shape[:-1] == W["S"].shape[:-1] and np.allclose(
            old["S"][..., :5], W["S"][..., :5].astype(np.float32).astype(np.float64), rtol=1e-4, atol=1e-2)
        print("  same predictions as the first step-11 test run (only more statistics kept): " + str(same))
    _wide_save(W, path, "test")
    return W


def _wide_band_mask(W, band):
    for lab_b, lo, hi in WIDE_BANDS:
        if lab_b == band:
            return (W["spread"] >= lo) & (W["spread"] < hi)
    raise KeyError(band)


def _wide_mae(W, cuff, band, col=0):
    """MAE (col 0) or MAE inside the range (col 3), pooled over the band's
    patients: array (designs, methods, targets)."""
    m = _wide_band_mask(W, band)
    ci = W["cuffs"].index(cuff)
    s = W["S"][m, ci].sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        if col == 0:
            return s[..., 0] / s[..., 1]
        if col == 3:
            return s[..., 3] / s[..., 4]
        if col == "outside":
            return (s[..., 0] - s[..., 3]) / (s[..., 1] - s[..., 4])
        if col == "inside share":
            return 100 * s[..., 4] / s[..., 1]
        if col == "ME":
            return s[..., 2] / s[..., 1]


def _wide_sd(W, cuff, band):
    """SD of the errors pooled over the band's patients: (designs, methods, targets)."""
    m = _wide_band_mask(W, band)
    s = W["S"][m, W["cuffs"].index(cuff)].sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        me = s[..., 2] / s[..., 1]
        return np.sqrt(np.maximum(s[..., 5] / s[..., 1] - me ** 2, 0) * s[..., 1] / np.maximum(s[..., 1] - 1, 1))


def crit2_limit(me):
    """ISO 81060-2 criterion 2: the largest SD of the per-subject mean errors
    for which 85 % of them lie within +/- 10 mmHg, given the mean error
    (6.95 mmHg at a mean error of 0, 4.79 at 5)."""
    from scipy.stats import norm
    me = abs(float(me))
    if me >= 10:
        return 0.0
    lo, hi = 0.01, 20.0
    for _ in range(60):
        sd = 0.5 * (lo + hi)
        p = norm.cdf((10 - me) / sd) - norm.cdf((-10 - me) / sd)
        lo, hi = (sd, hi) if p >= 0.85 else (lo, sd)
    return lo


def _grades(n, me, sd, mae, p5, p10, p15):
    bhs = "A" if (p5 >= 60 and p10 >= 85 and p15 >= 95) else "B" if (p5 >= 50 and p10 >= 75 and p15 >= 90) \
        else "C" if (p5 >= 40 and p10 >= 65 and p15 >= 85) else "D"
    ieee = "A" if mae <= 5 else "B" if mae <= 6 else "C" if mae <= 7 else "D"
    return bhs, ieee


def wide_standards(Wcv, Wte, cuff, band="all", subset="all"):
    """Every design (method chosen on the training patients of the band) and
    the calibration-free model, on the test patients: mean error, SD, MAE,
    % within 5/10/15 mmHg, BHS and IEEE 1708-2014 grades, AAMI/ISO 81060-2
    criteria 1 (|mean| <= 5, SD <= 8) and 2 (SD of the per-patient mean
    errors <= its limit), and ISO 81060-3's accuracy limits (|mean| <= 6,
    SD <= 10). subset='near': only readings whose true BP was within
    NEAR_MMHG of the calibration readings' mean, which is closer to a
    resting validation study."""
    import pandas as pd
    choice, best = wide_choose(Wcv, cuff, band)
    m = _wide_band_mask(Wte, band)
    ci = Wte["cuffs"].index(cuff)
    off = 0 if subset == "all" else 9
    rows = []
    entries = [(d, choice[d][best[d]], best[d]) for d in Wte["designs"] if best[d]]
    entries += [(d, choice[d]["cuff values alone"], "cuff values alone") for d in
                ("one level: 3 cuffs in 5 min", "low/middle/high: 10th/50th/90th centile")]
    entries += [("no cuff (calibration-free)", None, "-")] if subset == "all" else []
    for d, mi, meth in entries:
        for ti, t in enumerate(Wte["targets"]):
            if mi is None:
                P = Wte["CF"][m, ti]
            else:
                P = Wte["S"][m, ci, Wte["designs"].index(d), mi, ti]
            if subset == "all":
                se, se2, n, sae, n5, n10, n15 = P[:, 2], P[:, 5], P[:, 1], P[:, 0], P[:, 6], P[:, 7], P[:, 8]
            else:
                se, se2, n, sae, n5, n10, n15 = (P[:, 9], P[:, 10], P[:, 11], P[:, 12], P[:, 13], P[:, 14],
                                                  P[:, 15])
            N = n.sum()
            if N < 30:
                continue
            me = se.sum() / N
            sd = float(np.sqrt(max(se2.sum() / N - me ** 2, 0) * N / (N - 1)))
            mae = sae.sum() / N
            p5, p10, p15 = 100 * n5.sum() / N, 100 * n10.sum() / N, 100 * n15.sum() / N
            ok = n > 0
            pm_ = se[ok] / n[ok]                          # per-patient mean error
            sd2 = float(np.std(pm_, ddof=1)) if ok.sum() > 2 else np.nan
            lim2 = crit2_limit(me)
            bhs, ieee = _grades(N, me, sd, mae, p5, p10, p15)
            rows.append({"design": d, "method": meth, "target": t.upper(), "patients": int(ok.sum()),
                         "readings": int(N), "mean error": me, "SD": sd, "MAE": mae,
                         "% <=5": p5, "% <=10": p10, "% <=15": p15, "BHS": bhs, "IEEE 1708-2014": ieee,
                         "ISO 81060-2 crit. 1": "pass" if (abs(me) <= 5 and sd <= 8) else "fail",
                         "crit. 2 SD": sd2, "crit. 2 limit": lim2,
                         "ISO 81060-2 crit. 2": "pass" if sd2 <= lim2 else "fail",
                         "ISO 81060-3 accuracy": "pass" if (abs(me) <= 6 and sd <= 10) else "fail"})
    return pd.DataFrame(rows)


def wide_choose(W, cuff, band):
    """Per design: the best setting of every method family, and the best
    family, by the mean MAE of the targets in this band. Returns
    {design: {family: method index}}, {design: best family}."""
    mae = _wide_mae(W, cuff, band).mean(axis=-1)          # (designs, methods)
    fams = [m.split("|")[0] for m in W["methods"]]
    choice, best = {}, {}
    for di, d in enumerate(W["designs"]):
        choice[d] = {}
        for f in dict.fromkeys(fams):
            idx = [i for i, ff in enumerate(fams) if ff == f]
            vals = mae[di, idx]
            if np.isfinite(vals).any():
                choice[d][f] = idx[int(np.nanargmin(vals))]
        fam_ok = [f for f in choice[d] if f != "cuff values alone"]
        best[d] = min(fam_ok, key=lambda f: mae[di, choice[d][f]]) if fam_ok else None
    return choice, best


def wide_summary(Wcv, Wte, cuff):
    """Per swing band and design: patients, the best method (chosen on the
    training patients), and SBP / DBP MAE in cross-validation and on test,
    beside the cuff values alone and the calibration-free model."""
    import pandas as pd
    rows = []
    for band, _, _ in WIDE_BANDS:
        mc, mt = _wide_band_mask(Wcv, band), (_wide_band_mask(Wte, band) if Wte is not None else None)
        if mc.sum() < 5:
            continue
        choice, best = wide_choose(Wcv, cuff, band)
        mae_c = _wide_mae(Wcv, cuff, band)
        mae_t = _wide_mae(Wte, cuff, band) if (Wte is not None and mt.sum() >= 3) else None
        ins_t = _wide_mae(Wte, cuff, band, "inside share") if mae_t is not None else None
        for di, d in enumerate(Wcv["designs"]):
            f = best[d]
            if f is None:
                continue
            mi = choice[d][f]
            mi_c = choice[d]["cuff values alone"]
            r = {"SBP swing (P10-P90)": band, "patients (training / test)":
                 f"{int(mc.sum())} / {int(mt.sum()) if mt is not None else '-'}",
                 "design": d, "method": f + ("" if f == "average" else f" ({Wcv['methods'][mi].split('|')[1]})")}
            for ti, t in enumerate(Wcv["targets"]):
                r[f"CV {t.upper()}"] = float(mae_c[di, mi, ti])
            for ti, t in enumerate(Wcv["targets"]):
                r[f"test {t.upper()}"] = float(mae_t[di, mi, ti]) if mae_t is not None else np.nan
            if mae_t is not None and Wte["S"].shape[-1] > 5:
                sd_t = _wide_sd(Wte, cuff, band)
                for ti, t in enumerate(Wcv["targets"]):
                    r[f"test SD {t.upper()}"] = float(sd_t[di, mi, ti])
            for ti, t in enumerate(Wcv["targets"]):
                r[f"test {t.upper()}, cuff values alone"] = float(mae_t[di, mi_c, ti]) if mae_t is not None else np.nan
            r["test % of readings inside the calibrated SBP range"] = float(ins_t[di, mi, 0]) if ins_t is not None else np.nan
            rows.append(r)
        cfm = {}
        for nm, W_, msk in (("CV", Wcv, mc), ("test", Wte, mt)):
            if W_ is None or msk is None or msk.sum() < 3:
                continue
            s = W_["CF"][msk].sum(axis=0)
            for ti, t in enumerate(W_["targets"]):
                cfm[f"{nm} {t.upper()}"] = float(s[ti, 0] / s[ti, 1])
        rows.append({"SBP swing (P10-P90)": band, "patients (training / test)": rows[-1]["patients (training / test)"],
                     "design": "no cuff (calibration-free)", "method": "-", **cfm})
    return pd.DataFrame(rows)


def wide_figure(W, cuff, path=None, n_bins=8):
    """Per patient (cross-validation): SBP MAE with one level (3 cuffs in 5 min,
    average) minus with the low/middle/high designs (method chosen on all
    patients), against the patient's SBP swing; binned, mean +/- 95% CI."""
    import matplotlib.pyplot as plt
    ci = W["cuffs"].index(cuff)
    choice, best = wide_choose(W, cuff, "all")
    des = W["designs"]
    base_d = des.index("one level: 3 cuffs in 5 min")
    base_m = choice[des[base_d]]["average"]
    S = W["S"][:, ci]
    with np.errstate(invalid="ignore", divide="ignore"):
        base = S[:, base_d, base_m, 0, 0] / S[:, base_d, base_m, 0, 1]
    sw = W["spread"]
    edges = np.unique(np.nanquantile(sw, np.linspace(0, 1, n_bins + 1)))
    cols = {"low/middle/high: 10th/50th/90th centile": "#67a9cf", "low/middle/high: 5th/50th/95th centile": "#2166ac",
            "lowest/middle/highest reading": "#8b0000"}
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for d, col in cols.items():
        di = des.index(d)
        mi = choice[d][best[d]]
        with np.errstate(invalid="ignore", divide="ignore"):
            gain = base - S[:, di, mi, 0, 0] / S[:, di, mi, 0, 1]
        xs, ys, es = [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (sw >= a) & (sw <= b) & np.isfinite(gain)
            if m.sum() < 5:
                continue
            xs.append(np.median(sw[m]))
            ys.append(np.mean(gain[m]))
            es.append(1.96 * np.std(gain[m], ddof=1) / np.sqrt(m.sum()))
        ax.errorbar(xs, ys, yerr=es, fmt="o-", color=col, lw=1.6, ms=4, capsize=3, label=f"{d} ({best[d]})")
    ax.axhline(0, color="#444444", lw=0.7)
    ax.set_xlabel("patient's SBP swing during the recording, P10 to P90 (mmHg)")
    ax.set_ylabel("SBP MAE gained vs 3 cuffs at one level (mmHg)")
    ax.set_title(f"Does calibrating at low/middle/high help more with a wider swing? ({cuff})", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


Lab.levels_cv = _levels_cv
Lab.levels_test = _levels_test
Lab.wide_cv = _wide_cv
Lab.wide_test = _wide_test
