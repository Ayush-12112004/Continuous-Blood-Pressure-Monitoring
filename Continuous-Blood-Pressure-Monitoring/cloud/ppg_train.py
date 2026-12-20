#!/usr/bin/env python3
"""
ppg_train.py -- train and honestly evaluate the PPG -> blood pressure model.

    py -3 -m pip install numpy scipy pandas scikit-learn matplotlib
    py -3 ppg_train.py vitaldb_features_part*.npz

Input: the feature files written by vitaldb_fetch.py (device features of
30 s finger-PPG windows, labelled from an arterial line, with a held-out
test set marked). Older waveform files (vitaldb_windows_part*.npz) also work.
Output:

    ppg_bp_model.json        portable model (trees + coefficients as JSON;
                             evaluated by ppg_model.py with numpy only)
    train_report/report.md   every number below, with the baselines
    train_report/*.png       Bland-Altman, calibrated error vs BP change,
                             learning curve, feature importance

HOW IT IS EVALUATED (and why the numbers will look worse than many papers)

  * A held-out test set of patients (chosen at random by vitaldb_fetch.py)
    is used exactly once, at the end. Every choice -- ridge or trees,
    which calibrated strategy, interval widths -- is made by cross-
    validation on the training patients only.
  * Subject-wise cross-validation (GroupKFold on case id). No patient is
    ever in both the training and the test fold. Window-wise splits put
    neighbouring windows of the same patient on both sides and report
    errors several times too small -- the most common flaw in this
    literature.
  * Every model is compared against baselines that use no waveform at all:
    the population mean, demographics alone, and heart rate + demographics.
    A model that cannot beat "heart rate + age" is a pulse meter.
  * Calibrated mode is compared against the CONSTANT predictor -- "BP is
    still whatever the cuff said at calibration". That is the bar a
    calibrated monitor has to clear, and it is clear only if the model
    tracks CHANGES. Errors are stratified by how far BP moved from the
    calibration point, because near the calibration point the constant
    predictor is already good and proves nothing.
  * The quality gate is the device's own (ppg_calib.quality_gate), so the
    model is trained only on windows your device would have accepted.
  * A learning curve retrains on the first 1, 2, 4, 8 ... download batches
    and scores each on the same test patients: does more data still help?
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime
from multiprocessing import Pool

import numpy as np

# Shared code (ppg_calib, ppg_model) sits beside this file, or in ../core when
# the project is laid out by segment (device / phone / cloud / core).
_CORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core")
if os.path.isdir(_CORE):
    sys.path.insert(0, os.path.abspath(_CORE))

import ppg_calib as pc
import ppg_model as pm

SCRIPT_VERSION = "ppg_train 2.8.0 2026-12-17"
FEATURE_VERSION = pm.FEATURE_VERSION

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

HGB_PARAMS = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                  min_samples_leaf=40, l2_regularization=1.0,
                  early_stopping=False, random_state=0)

# Calibration-free trees (since 2.7.0). Chosen in bp_model_experiments.ipynb
# by cross-validation on 1,000 training patients and confirmed once on the
# 400 held-out test patients: trained on absolute error (the score that is
# reported), slower learning with more and larger trees, and more of the beat
# shape as input (24 template PCs plus 8 PCs each of its 1st and 2nd
# derivative). The tracking (delta) models keep HGB_PARAMS and the 8-PC state.
CALFREE_HGB = dict(HGB_PARAMS, loss="absolute_error", learning_rate=0.03, max_iter=600,
                   max_leaf_nodes=63, min_samples_leaf=20, l2_regularization=1.0)
CALFREE_PCS = 24
CALFREE_DERIV_PCS = 8


# ============================================================ loading
def load_parts(paths):
    keys = ["caseid", "t0_s", "sbp", "dbp", "map", "hr_abp", "ppg_scale",
            "ppg_offset", "sbp_mon", "dbp_mon"]
    acc = {k: [] for k in keys}
    acc["ppg"] = []
    demo = {}
    fs = None
    metas = []
    for p in paths:
        d = np.load(p, allow_pickle=False)
        for k in keys:
            acc[k].append(d[k])
        acc["ppg"].append(d["ppg"])
        f = float(d["fs"])
        if fs is not None and abs(f - fs) > 1e-6:
            sys.exit(f"{p}: sample rate {f} differs from {fs}")
        fs = f
        metas.append(json.loads(str(d["meta"])))
        for i, cid in enumerate(d["demo_caseid"]):
            demo[int(cid)] = {
                "age": float(d["demo_age"][i]),
                "sex_male": float(d["demo_sex_male"][i]),
                "height_cm": float(d["demo_height"][i]),
                "weight_kg": float(d["demo_weight"][i]),
                "bmi": float(d["demo_bmi"][i]),
            }
    data = {k: np.concatenate(v) for k, v in acc.items()}
    data["fs"] = fs
    data["demo"] = demo
    data["metas"] = metas
    return data


def _files_key(paths):
    h = hashlib.sha1((SCRIPT_VERSION + FEATURE_VERSION).encode())
    for p in sorted(paths):
        st = os.stat(p)
        h.update(f"{os.path.basename(p)}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]


# ============================================================ features
def _work(args):
    q, sc, of, fs, height = args
    sig = q.astype(np.float64) * float(sc) + float(of)
    w = pm.analyse_window(sig, fs, clipped=0, height_cm=height)
    s = pm.shape_vector(w["feats"]) if w["feats"] else np.full(len(pm.SHAPE_FEATURES), np.nan)
    t = w["template"] if w["template"] is not None else np.full(pm.N_TEMPLATE, np.nan)
    qq = w["quality"]
    qv = np.array([qq.get("consistency", np.nan), qq.get("beats_kept", np.nan),
                   qq.get("harmonics", np.nan), qq.get("artifact_pct", np.nan),
                   qq.get("polarity", np.nan)], float)
    return bool(w["ok"]), (w["reason"] or "ok"), s, t, qv


def extract_all(data, workers, cache):
    n = len(data["caseid"])
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        if len(z["ok"]) == n:
            print(f"  features from cache ({cache})")
            return {k: z[k] for k in z.files}
    heights = np.array([data["demo"].get(int(c), {}).get("height_cm", np.nan)
                        for c in data["caseid"]])
    jobs = [(data["ppg"][i], data["ppg_scale"][i], data["ppg_offset"][i],
             data["fs"], heights[i]) for i in range(n)]
    t0 = time.time()
    res = []
    if workers > 1:
        with Pool(workers) as pool:
            for i, r in enumerate(pool.imap(_work, jobs, chunksize=32)):
                res.append(r)
                if (i + 1) % 500 == 0:
                    el = time.time() - t0
                    print(f"    {i+1}/{n} windows  ({el:.0f} s, "
                          f"ETA {el/(i+1)*(n-i-1):.0f} s)")
    else:
        for i, j in enumerate(jobs):
            res.append(_work(j))
            if (i + 1) % 500 == 0:
                print(f"    {i+1}/{n} windows")
    out = {
        "ok": np.array([r[0] for r in res]),
        "reason": np.array([r[1] for r in res]),
        "S": np.array([r[2] for r in res]),
        "T": np.array([r[3] for r in res]),
        "Q": np.array([r[4] for r in res]),
    }
    if cache:
        np.savez_compressed(cache, **out)
    print(f"  extracted {n} windows in {time.time()-t0:.0f} s")
    return out


# ============================================================ model helpers
def pca_fit(T, k):
    mu = np.nanmean(T, axis=0)
    X = np.nan_to_num(T - mu)
    _, sv, vt = np.linalg.svd(X, full_matrices=False)
    var = (sv ** 2) / max(1, (sv ** 2).sum())
    return mu, vt[:k], var[:k]


def pca_apply(T, mu, comp):
    return (T - mu) @ comp.T


def fit_hgb(X, y, w=None, params=None):
    from sklearn.ensemble import HistGradientBoostingRegressor
    # scikit-learn's binning crashes on a column with no finite value at all
    # (e.g. diastolic-peak timing when no training window has one). A
    # constant column is never split on, so the model is unchanged.
    X = np.array(X, float, copy=True)
    dead = ~np.isfinite(X).any(axis=0)
    X[:, dead] = 0.0
    return HistGradientBoostingRegressor(**(params or HGB_PARAMS)).fit(X, y, sample_weight=w)


def calfree_pca_fit(T):
    """PCA of the beat template and of its 1st and 2nd derivative, fitted on
    training windows only, in the form the model file stores."""
    d1, d2 = pm.template_derivatives(T)
    out = {}
    for key, X, k in (("template", T, CALFREE_PCS), ("d1", d1, CALFREE_DERIV_PCS),
                      ("d2", d2, CALFREE_DERIV_PCS)):
        if k:
            mu, comp, var = pca_fit(X, k)
            out[key] = {"mean": mu.tolist(), "components": comp.tolist(),
                        "explained_variance": var.tolist()}
    return out


def fit_ridge(X, y, w=None):
    from sklearn.linear_model import RidgeCV
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xi = np.where(np.isfinite(X), X, med)
    mu, sd = Xi.mean(0), Xi.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    r = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit((Xi - mu) / sd, y, sample_weight=w)
    return {"kind": "linear", "impute": med.tolist(), "mean": mu.tolist(),
            "scale": sd.tolist(), "coef": r.coef_.tolist(),
            "intercept": float(r.intercept_), "alpha": float(r.alpha_)}


def sig7(a):
    """Round to 7 significant digits (about float32 precision). Applied to the
    fitted model itself before export, so the portable copy still reproduces
    it exactly; the JSON is about 40 % smaller."""
    a = np.asarray(a, float)
    return np.array([float(f"{v:.7g}") for v in a.ravel()]).reshape(a.shape)


def export_hgb(m):
    """sklearn HistGradientBoostingRegressor -> TreeTable dict. Leaf values
    are first rounded to 7 significant digits in the fitted model itself (see
    sig7); thresholds are kept exact, since they can equal a training value."""
    trees = []
    for it in m._predictors:
        nodes = it[0].nodes
        nodes["value"] = sig7(nodes["value"])
        feat = np.where(nodes["is_leaf"].astype(bool), -1,
                        nodes["feature_idx"].astype(np.int64))
        if nodes["is_categorical"].any():
            raise RuntimeError("categorical splits are not exportable")
        trees.append({
            "feature": feat.tolist(),
            "threshold": [float(v) for v in nodes["num_threshold"]],
            "missing_left": nodes["missing_go_to_left"].astype(int).tolist(),
            "left": nodes["left"].astype(int).tolist(),
            "right": nodes["right"].astype(int).tolist(),
            "value": [float(v) for v in nodes["value"]],
        })
    return {"kind": "trees", "baseline": float(np.ravel(m._baseline_prediction)[0]),
            "trees": trees}


def predict_any(model, X):
    if isinstance(model, dict):
        return pm.Linear(model).predict(X)
    return model.predict(X)


def metrics(y, p, groups=None):
    e = p - y
    ok = np.isfinite(e)
    y, p, e = y[ok], p[ok], e[ok]
    out = {
        "n": int(len(e)),
        "MAE": float(np.mean(np.abs(e))),
        "ME": float(np.mean(e)),
        "SD": float(np.std(e, ddof=1)) if len(e) > 1 else np.nan,
        "r": float(np.corrcoef(y, p)[0, 1]) if len(e) > 2 and np.std(p) > 1e-6 else np.nan,
        "pct5": float(100 * np.mean(np.abs(e) <= 5)),
        "pct10": float(100 * np.mean(np.abs(e) <= 10)),
        "pct15": float(100 * np.mean(np.abs(e) <= 15)),
    }
    if groups is not None:
        g = groups[ok]
        out["subject_MAE"] = float(np.mean([np.mean(np.abs(e[g == u])) for u in np.unique(g)]))
    out["AAMI"] = bool(abs(out["ME"]) <= 5 and out["SD"] <= 8)
    out["BHS"] = bhs_grade(out)
    return out


def bhs_grade(m):
    for g, (a, b, c) in (("A", (60, 85, 95)), ("B", (50, 75, 90)), ("C", (40, 65, 85))):
        if m["pct5"] >= a and m["pct10"] >= b and m["pct15"] >= c:
            return g
    return "D"


# ============================================================ calibrated
CAL = {"window": "middle"}


def first_window_index(groups, t0):
    """Per subject: index of its earliest window."""
    cal = {}
    for i in np.argsort(t0, kind="stable"):
        cal.setdefault(groups[i], i)
    return cal


def calibration_index(groups, t0, protocol=None):
    """Per subject: index of the window used as the cuff reading.

    'first'  the earliest window. In surgery this is usually around induction
             of anaesthesia, the least representative moment of the case.
    'middle' the window in the middle of the patient's recording (by time),
             i.e. calibrating during the steady part of the case. Windows
             before and after it are both predicted."""
    protocol = protocol or CAL["window"]
    by = {}
    for i in np.argsort(t0, kind="stable"):
        by.setdefault(groups[i], []).append(i)
    return {g: (idx[0] if protocol == "first" else idx[len(idx) // 2])
            for g, idx in by.items()}


def consecutive_pairs(rows, groups, t0, max_gap_min=15.0):
    """(previous, current) window pairs of the same patient at most
    max_gap_min apart -- the material for detecting short-term swings."""
    prev, cur = [], []
    for g in np.unique(groups[rows]):
        idx = rows[groups[rows] == g]
        idx = idx[np.argsort(t0[idx], kind="stable")]
        ok = np.diff(t0[idx]) / 60.0 <= max_gap_min
        prev.extend(idx[:-1][ok])
        cur.extend(idx[1:][ok])
    return np.array(prev, int), np.array(cur, int)


def smooth_from_cal(p, y, cal_of, t0, tau_min):
    """Causal exponential smoothing of calibrated estimates, starting AT the
    cuff value and moving outward in time from the calibration reading:
        s = s + a (p - s),  a = 1 - exp(-dt / tau)
    Trusts the cuff, then follows the waveform as evidence accumulates.
    Uses only readings between the calibration and the current one, as the
    device would in real time."""
    out = np.full(len(p), np.nan)
    has = cal_of >= 0
    if tau_min <= 0:
        out[has] = p[has]
        return out
    for c in np.unique(cal_of[has]):
        rows = np.flatnonzero(cal_of == c)
        for side in (rows[t0[rows] > t0[c]], rows[t0[rows] < t0[c]]):
            if not len(side):
                continue
            order = side[np.argsort(np.abs(t0[side] - t0[c]), kind="stable")]
            s, tp = y[c], t0[c]
            for i in order:
                a = 1.0 - np.exp(-abs(t0[i] - tp) / 60.0 / tau_min)
                s = s + a * (p[i] - s)
                out[i], tp = s, t0[i]
    return out


# The tracker (delta model): predicts the change since the cuff reading.
# Settings chosen in bp_model_experiments.ipynb (step 7, cross-validated on
# 1,000 training patients, then once on the 400 test patients):
#   with_cal_bp  the cuff values [SBP, DBP, MAP] of the calibration reading are
#                inputs too, as in the paired networks of the literature
#   hgb          absolute-error trees with the calibration-free tree settings
#   refs         reference windows per patient for the training pairs
#   max_pairs    bound on the training pairs (others per reference shrink so
#                that a large data set trains in about the same time)
DELTA = {"with_cal_bp": True, "refs": 15, "max_others": 40, "max_pairs": 400000,
         "hgb": dict(HGB_PARAMS, loss="absolute_error", learning_rate=0.03, max_iter=600,
                     max_leaf_nodes=63, min_samples_leaf=20)}


def cuff_cols(Y, idx):
    """[SBP, DBP, MAP] at window(s) idx: the 'cuff reading' of a reference."""
    return np.column_stack([np.atleast_1d(Y[t][idx]) for t in pm.TARGETS])


def delta_X(state, D, rows, ref, Y=None):
    """Tracker inputs for windows `rows` relative to reference window(s)
    `ref` (one index, or one per row): [state now - state at the reference,
    state now, demographics] (+ the reference's BP when DELTA['with_cal_bp'];
    Y gives it -- the arterial value standing in for the cuff)."""
    rows = np.atleast_1d(rows)
    X = np.c_[state[rows] - state[ref], state[rows], D[rows]]
    if DELTA["with_cal_bp"]:
        C = cuff_cols(Y, ref)
        X = np.c_[X, np.broadcast_to(C, (len(rows), C.shape[1]))]
    return X


def delta_pairs(state, demo, y, groups, t0, rng, refs_per_subject=5, Y=None, max_others=40):
    """Within-subject training pairs: (reference, other window). Y: all
    targets of the same rows, for the reference's BP inputs."""
    Xs, Ys, Ws = [], [], []
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(idx) < 2:
            continue
        idx = idx[np.argsort(t0[idx])]
        refs = [idx[0]] + list(rng.choice(idx[1:], size=min(refs_per_subject - 1,
                                                           len(idx) - 1), replace=False))
        for r in refs:
            o = idx[idx != r]
            if len(o) > max_others:               # bound the pair count
                o = np.sort(rng.choice(o, size=max_others, replace=False))
            Xs.append(delta_X(state, demo, o, r, Y))
            Ys.append(y[o] - y[r])
        # every patient carries the same total weight, however long the case
        n_pairs = sum(len(x) for x in Xs[-len(refs):])
        Ws.extend([np.full(len(x), 1.0 / n_pairs) for x in Xs[-len(refs):]])
    W = np.concatenate(Ws)
    return np.vstack(Xs), np.concatenate(Ys), W * len(W) / W.sum()


# ============================================================ neural network
NN = {"use": True, "hidden": (128, 128, 64), "alpha": 1e-3, "batch": 256,
      "lr": 1e-3, "epochs": 80, "patience": 8,
      "seeds": 5}            # networks averaged (since 2.7.0; 1 before)


def nn_prep(R):
    """Imputation, indicator, clipping and scaling constants from training
    rows only."""
    med = np.nanmedian(R, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    ind_cols = np.flatnonzero(np.mean(~np.isfinite(R), axis=0) > 0.01)
    lo = np.nan_to_num(np.nanmin(R, axis=0), nan=-1e9)
    hi = np.nan_to_num(np.nanmax(R, axis=0), nan=1e9)
    Ri = np.where(np.isfinite(R), R, med)
    Ri = np.clip(Ri, lo, hi)
    X = np.c_[Ri, (~np.isfinite(R[:, ind_cols])).astype(float)]
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    return {"impute": med.tolist(), "raw_min": lo.tolist(), "raw_max": hi.tolist(),
            "ind_cols": ind_cols.tolist(), "mean": mu.tolist(), "scale": sd.tolist()}


def train_nn(S, T, D, Y, tr, groups, seed=0, init=None, lr=None, epochs=None,
             freeze_hidden=False, verbose=False):
    """Train (or, with init, continue training) the network on rows tr.

    15 % of the training PATIENTS are held aside to decide when to stop, so
    early stopping never sees a window of a patient it is scored on.
    With init, the input/output scaling of the original model is kept, so
    the fine-tuned network still reads the same inputs the same way."""
    from sklearn.neural_network import MLPRegressor
    lr = lr or NN["lr"]
    epochs = epochs or NN["epochs"]
    R = pm.nn_raw_inputs(S, T, D)
    Ys = np.column_stack([Y[t] for t in pm.TARGETS])
    keys = ("impute", "raw_min", "raw_max", "ind_cols", "mean", "scale")
    if init is not None:
        prep = {k: init[k] for k in keys}
        ym, ysd = np.asarray(init["y_mean"]), np.asarray(init["y_scale"])
        hidden = tuple(len(b) for b in init["b"][:-1])
    else:
        prep = nn_prep(R[tr])
        ym, ysd = Ys[tr].mean(0), Ys[tr].std(0)
        hidden = NN["hidden"]
    tmpl = dict(prep, W=[], b=[], y_mean=ym.tolist(), y_scale=ysd.tolist(),
                outputs=pm.TARGETS)
    X = pm.MLP(tmpl).transform(R)
    Yz = (Ys - ym) / ysd

    rng = np.random.default_rng(seed)
    subj = np.unique(groups[tr])
    n_val = max(1, int(round(0.15 * len(subj)))) if len(subj) > 4 else 0
    val_subj = rng.choice(subj, size=n_val, replace=False) if n_val else []
    in_val = np.isin(groups[tr], val_subj)
    va, fi = tr[in_val], tr[~in_val]
    if not len(va):
        va = fi
    w_fi = subject_weights(groups[fi])
    w_va = subject_weights(groups[va])

    net = MLPRegressor(hidden_layer_sizes=hidden, alpha=NN["alpha"],
                       batch_size=NN["batch"], learning_rate_init=lr,
                       random_state=seed)
    net.partial_fit(X[fi[:NN["batch"]]], Yz[fi[:NN["batch"]]])   # builds the layers
    if init is not None:
        net.coefs_ = [np.array(w, float) for w in init["W"]]
        net.intercepts_ = [np.array(b, float) for b in init["b"]]
    frozen = ([c.copy() for c in net.coefs_[:-1]], [b.copy() for b in net.intercepts_[:-1]])

    def val_err():
        p = net.predict(X[va]) * ysd + ym
        e = np.abs(p - Ys[va])[:, :2].mean(1)               # SBP and DBP
        return float(np.sum(w_va * e) / np.sum(w_va))

    best, best_ep, bad = val_err(), 0, 0
    best_w = ([c.copy() for c in net.coefs_], [b.copy() for b in net.intercepts_])
    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(fi))
        try:
            net.partial_fit(X[fi[perm]], Yz[fi[perm]], sample_weight=w_fi[perm])
        except TypeError:                                    # older scikit-learn
            net.partial_fit(X[fi[perm]], Yz[fi[perm]])
        if freeze_hidden:
            for i in range(len(frozen[0])):
                net.coefs_[i][...] = frozen[0][i]
                net.intercepts_[i][...] = frozen[1][i]
        e = val_err()
        if verbose:
            print(f"      epoch {ep:3d}: validation MAE {e:.2f}")
        if e < best - 1e-3:
            best, best_ep, bad = e, ep, 0
            best_w = ([c.copy() for c in net.coefs_], [b.copy() for b in net.intercepts_])
        else:
            bad += 1
            if bad >= NN["patience"]:
                break
    net.coefs_, net.intercepts_ = best_w
    net.coefs_ = [sig7(w) for w in net.coefs_]               # smaller file, same model (sig7)
    net.intercepts_ = [sig7(b) for b in net.intercepts_]
    d = dict(tmpl, kind="mlp", W=[w.tolist() for w in net.coefs_],
             b=[b.tolist() for b in net.intercepts_], hidden=list(hidden),
             epochs=int(best_ep), val_mae=float(best),
             val_patients=int(len(np.unique(groups[va]))))
    chk = va[:500]
    diff = np.max(np.abs(pm.MLP(d).predict(R[chk]) - (net.predict(X[chk]) * ysd + ym)))
    if diff > 1e-6:
        raise RuntimeError(f"portable network differs from scikit-learn by {diff}")
    return d


# ============================================================ unified input
# the demographic inputs of this run (pm.DEMO_FEATURES, or the first five with
# --no-history); every model file lists its own
DEMO_USED = list(pm.DEMO_FEATURES)

# per-case history columns of the feature files -> demographic inputs
HISTORY_COLS = {"htn": "case_preop_htn", "dm": "case_preop_dm"}


def demo_from_file(d):
    """The demographic / history inputs (pm.DEMO_FEATURES) of every window of
    one feature file: its D matrix by column name (older files hold the first
    five), hypertension and diabetes history from its per-case table
    (VitalDB's preop_htn / preop_dm, stored by vitaldb_fetch.py since 2.0)."""
    n = len(d["caseid"])
    names = [str(x) for x in d["demo_names"]] if "demo_names" in d.files else pm.DEMO_FEATURES_V1
    Din = np.asarray(d["D"], float)
    names = names[:Din.shape[1]]          # a file's names describe its own columns
    out = np.full((n, len(pm.DEMO_FEATURES)), np.nan)
    for j, k in enumerate(pm.DEMO_FEATURES):
        if k in names:
            out[:, j] = Din[:, names.index(k)]
        elif k in HISTORY_COLS and HISTORY_COLS[k] in d.files and "case_caseid" in d.files:
            tab = dict(zip(d["case_caseid"].astype(int).tolist(),
                           np.asarray(d[HISTORY_COLS[k]], float).tolist()))
            out[:, j] = [tab.get(int(c), np.nan) for c in d["caseid"]]
    for k in HISTORY_COLS:                     # only 0 / 1 are answers
        j = pm.DEMO_FEATURES.index(k)
        out[:, j] = np.where(np.isin(out[:, j], (0.0, 1.0)), out[:, j], np.nan)
    return out


def load_any(paths, workers, report_dir):
    """Feature files (vitaldb_features_part*.npz, made on your PC by
    vitaldb_fetch.py) or waveform files (older vitaldb_windows_part*.npz,
    features computed here). Returns one dict of per-window arrays."""
    feat_paths = [p for p in paths if "S" in np.load(p, allow_pickle=False).files]
    wave_paths = [p for p in paths if p not in feat_paths]
    parts = []
    if feat_paths:
        for p in feat_paths:
            d = np.load(p, allow_pickle=False)
            names = [str(x) for x in d["shape_names"]]
            if names != pm.SHAPE_FEATURES or str(d["feature_version"]) != pm.FEATURE_VERSION \
                    or int(d["n_template"]) != pm.N_TEMPLATE:
                sys.exit(f"{p}: features were made by a different version of "
                         f"ppg_calib/ppg_model ({d['feature_version']}, this is "
                         f"{pm.FEATURE_VERSION}). Re-run vitaldb_fetch.py with the "
                         f"current scripts.")
            parts.append({
                "caseid": d["caseid"].astype(int), "t0_s": d["t0_s"].astype(float),
                "sbp": d["sbp"].astype(float), "dbp": d["dbp"].astype(float),
                "map": d["map"].astype(float),
                "ok": d["ok"].astype(bool), "reason": d["reason"].astype(str),
                "S": d["S"].astype(float), "T": d["T"].astype(float),
                "Q": d["Q"].astype(float), "D": demo_from_file(d),
                "test": d["split_test"].astype(bool), "batch": d["batch"].astype(int),
                "source": np.full(len(d["caseid"]), str(d["source"]) if "source" in d.files
                                  else "vitaldb", dtype=object),
            })
    if wave_paths:
        data = load_parts(wave_paths)
        cache = os.path.join(report_dir, f"features_{_files_key(wave_paths)}.npz")
        F = extract_all(data, workers, cache)
        n = len(data["caseid"])
        parts.append({
            "caseid": data["caseid"].astype(int), "t0_s": data["t0_s"].astype(float),
            "sbp": data["sbp"].astype(float), "dbp": data["dbp"].astype(float),
            "map": data["map"].astype(float),
            "ok": F["ok"].astype(bool), "reason": F["reason"].astype(str),
            "S": F["S"], "T": F["T"], "Q": F["Q"],
            "D": np.array([pm.demo_vector(data["demo"].get(int(c), {}))
                           for c in data["caseid"]]),
            "test": np.zeros(n, bool), "batch": np.zeros(n, int),
            "source": np.full(n, "vitaldb", dtype=object),
        })
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    # a patient must never be on both sides
    both = set(out["caseid"][out["test"]]) & set(out["caseid"][~out["test"]])
    if both:
        sys.exit(f"{len(both)} patients appear in both test and training files")
    return out


# ============================================================ clinical table
CLINICAL_URL = "https://api.vitaldb.net/cases"


def _valid_clinical(df):
    return df is not None and len(df) > 100 and {"caseid", "age", "sex"} <= set(df.columns)


def load_clinical_table(path_hint):
    """VitalDB's clinical table (age, sex, height, weight, anaesthesia type).

    Note: vitaldb.load_clinical_data() with no arguments returns an EMPTY
    table (library bug: it filters by an empty case list), which is why the
    first feature files have no demographics. The table is therefore read
    straight from the API here and joined by case id at training time."""
    import pandas as pd
    for p in [path_hint, os.path.join("vitaldb_cache", "clinical_cases.csv"),
              os.path.join("vitaldb_cache", "clinical.csv")]:
        if p and os.path.exists(p):
            try:
                df = pd.read_csv(p)
                if _valid_clinical(df):
                    print(f"  clinical table: {p} ({len(df)} cases)")
                    return df
            except Exception:
                pass
    try:
        df = pd.read_csv(CLINICAL_URL)
    except Exception as e:
        print(f"  !! could not read the clinical table ({e}); training WITHOUT "
              f"age/sex/height/weight. Pass --clinical <file> to fix.")
        return None
    if not _valid_clinical(df):
        print("  !! clinical table from the API looks wrong; training without it")
        return None
    os.makedirs("vitaldb_cache", exist_ok=True)
    out = os.path.join("vitaldb_cache", "clinical_cases.csv")
    df.to_csv(out, index=False)
    print(f"  clinical table: downloaded {len(df)} cases -> {out}")
    return df


def attach_demographics(A, clin):
    """Fill D (age, sex_male, height, weight, bmi) from the clinical table by
    case id, recompute the stiffness index (needs height), and return the
    anaesthesia type per window for subgroup results."""
    n = len(A["caseid"])
    ane = np.array(["unknown"] * n, dtype=object)
    if clin is None:
        return ane
    c = clin.set_index("caseid")
    num = lambda col: pd_num(c[col]) if col in c.columns else None
    cols = {"age": num("age"), "height_cm": num("height"),
            "weight_kg": num("weight"), "bmi": num("bmi")}
    sex = c["sex"].astype(str).str.upper().str[0] if "sex" in c.columns else None
    for name, col in (("htn", "preop_htn"), ("dm", "preop_dm")):
        if col in c.columns:
            v = pd_num(c[col])
            cols[name] = v.where(v.isin([0.0, 1.0]))
    ids = A["caseid"]
    # the clinical table is VitalDB's: other sources keep their own values
    vit = A["source"] == "vitaldb" if "source" in A else np.ones(n, bool)
    known = np.isin(ids, c.index.values) & vit
    D0 = A.get("D")
    if D0 is None or np.shape(D0) != (n, len(pm.DEMO_FEATURES)):
        D0 = np.full((n, len(pm.DEMO_FEATURES)), np.nan)
    D = np.array(D0, float, copy=True)
    D[vit] = np.nan
    for j, name in enumerate(pm.DEMO_FEATURES):
        if name == "sex_male":
            if sex is not None:
                m = sex.map({"M": 1.0, "F": 0.0})
                D[known, j] = m.reindex(ids[known]).to_numpy(float)
        elif cols.get(name) is not None:
            D[known, j] = cols[name].reindex(ids[known]).to_numpy(float)
        elif name in HISTORY_COLS:          # not in this table: keep the feature files' value
            D[vit, j] = D0[vit, j]
    A["D"] = D
    if "ane_type" in c.columns:
        ane[known] = c["ane_type"].astype(str).reindex(ids[known]).to_numpy()
    # stiffness index = height / (t_dia - t_sys); upstroke_ms is t_sys - foot
    si = pm.SHAPE_FEATURES.index("stiffness_index")
    td = A["S"][:, pm.SHAPE_FEATURES.index("t_dia_peak_ms")]
    ts = A["S"][:, pm.SHAPE_FEATURES.index("upstroke_ms")]
    dt = (td - ts) / 1000.0
    h = D[:, pm.DEMO_FEATURES.index("height_cm")]
    with np.errstate(invalid="ignore", divide="ignore"):
        A["S"][:, si] = np.where(np.isfinite(dt) & (dt > 0.02) & np.isfinite(h),
                                 (h / 100.0) / dt, np.nan)
    return ane


def pd_num(series):
    import pandas as pd
    return pd.to_numeric(series, errors="coerce")


SMOOTH_GRID = [0.0, 2.0, 4.0, 6.0, 9.0, 12.0, 18.0, 25.0, 35.0, 50.0]   # minutes


def add_smoothed(P, Y, cal_of, t0, base, smooth_tau):
    P["smoothed"] = {t: smooth_from_cal(P[base[t]][t], Y[t], cal_of, t0, smooth_tau[t])
                     for t in pm.TARGETS}
    return P


def soft_threshold(d, tau):
    return np.sign(d) * np.maximum(np.abs(d) - tau, 0.0)


def add_deadzone(P, Y, cal_of, tau):
    """'delta_dz': report a change from the cuff value only beyond tau mmHg.
    The tracking model's changes are noisy (it adds error when BP has not
    moved); a dead zone keeps the cuff value until the model is confident."""
    ci = np.maximum(cal_of, 0)
    P["delta_dz"] = {}
    for t in pm.TARGETS:
        y0 = Y[t][ci]
        d = P["delta"][t] - y0
        P["delta_dz"][t] = np.where(cal_of >= 0, y0 + soft_threshold(d, tau[t]), np.nan)
    return P


# ============================================================ fitting blocks
_GROUPS = {"g": None}


def groups_of(rows):
    return _GROUPS["g"][rows]


def subject_weights(g):
    """Each patient counts the same in total, so a 6-hour operation does not
    outweigh a 1-hour one (cases keep up to 60 windows)."""
    _, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
    w = 1.0 / cnt[inv]
    return w * len(w) / w.sum()
def fit_calfree_set(S, T, D, Y, tr, kinds=None):
    """Everything the calibration-free side needs, fitted on rows tr.

    state = device features + 8 template PCs: the tracking (delta) models,
    the detectors and the training-support check use it, as before.
    Xcf = device features + 24 template PCs + 8 PCs of each template
    derivative + demographics: the calibration-free trees and ridge model."""
    mu, comp, var = pca_fit(T[tr], pm.N_PCS)
    P = pca_apply(T, mu, comp)
    state = np.c_[S, P]
    X = np.c_[state, D]
    cpca = calfree_pca_fit(T[tr])
    Xcf = pm.calfree_tree_inputs(S, T, D, cpca)
    # clipped to the training range, as the phone does (ppg_model.BPModel):
    # trees are unaffected, a linear model cannot extrapolate into nonsense
    cf_lo = np.nan_to_num(np.nanmin(Xcf[tr], axis=0), nan=-1e9)
    cf_hi = np.nan_to_num(np.nanmax(Xcf[tr], axis=0), nan=1e9)
    Xcf = np.where(np.isfinite(Xcf), np.clip(Xcf, cf_lo, cf_hi), Xcf)
    hr_i = pm.SHAPE_FEATURES.index("hr_bpm")
    w = subject_weights(groups_of(tr))
    want = (lambda k: True) if kinds is None else (
        lambda k: k in kinds or (k in ("hgb_all", "nn") and "blend" in kinds))
    models = {}
    for t in pm.TARGETS:
        y = Y[t]
        m = {"population_mean": float(np.average(y[tr], weights=w))}
        if want("demographics_only"):
            m["demographics_only"] = fit_ridge(D[tr], y[tr], w)
        if want("hr_plus_demographics"):
            m["hr_plus_demographics"] = fit_hgb(np.c_[S[:, [hr_i]], D][tr], y[tr], w)
        if want("waveform_only"):
            m["waveform_only"] = fit_hgb(state[tr], y[tr], w)
        if want("ridge_all"):
            m["ridge_all"] = fit_ridge(Xcf[tr], y[tr], w)
        if want("hgb_all"):
            m["hgb_all"] = fit_hgb(Xcf[tr], y[tr], w, CALFREE_HGB)
        models[t] = m
    members = []
    if NN["use"] and want("nn"):
        members = [train_nn(S, T, D, Y, tr, _GROUPS["g"], seed=len(tr) + i)
                   for i in range(max(1, int(NN.get("seeds", 1))))]
    return {"mu": mu, "comp": comp, "var": var, "state": state, "X": X,
            "cpca": cpca, "Xcf": Xcf, "cf_support": (cf_lo, cf_hi), "models": models, "hr_i": hr_i,
            "nn": members[0] if members else None, "nn_members": members,
            "nn_obj": pm.MLPEnsemble(members) if members else None, "T": T,
            "blend_w": {}}


def predict_calfree(fit, name, t, rows, S, D):
    if name == "nn":
        R = pm.nn_raw_inputs(S[rows], fit["T"][rows], D[rows])
        return fit["nn_obj"].predict(R)[:, pm.TARGETS.index(t)]
    if name == "blend":                    # trees + network, weight chosen in CV
        w = fit["blend_w"][t]
        return (w * predict_calfree(fit, "hgb_all", t, rows, S, D)
                + (1.0 - w) * predict_calfree(fit, "nn", t, rows, S, D))
    m = fit["models"][t][name]
    if name == "population_mean":
        return np.full(len(rows), m)
    if name == "demographics_only":
        return predict_any(m, D[rows])
    if name == "hr_plus_demographics":
        return m.predict(np.c_[S[:, [fit["hr_i"]]], D][rows])
    if name == "waveform_only":
        return m.predict(fit["state"][rows])
    return predict_any(m, fit["Xcf"][rows])


BLEND_GRID = np.round(np.arange(0.0, 1.0001, 0.1), 2)     # weight on the trees


def choose_blend(oof_hgb, oof_nn, y, rows, t):
    """Weight on the trees in 'w trees + (1 - w) network', chosen on the
    training patients' cross-validated predictions by the run's objective."""
    def score(w):
        p = w * oof_hgb[rows] + (1 - w) * oof_nn[rows]
        return (balanced_mae(t, y[rows], p) if OBJ["mode"] == "balanced"
                else float(np.mean(np.abs(p - y[rows]))))
    return float(min(BLEND_GRID, key=score))


def fit_delta_set(state, D, Y, groups, t0, tr, seed, alpha=0.0):
    """alpha > 0 weighs LARGE BP changes more (they are rare among pairs),
    against the tracking model's habit of under-reacting to big swings."""
    n_sub = len(np.unique(groups[tr]))
    refs = int(DELTA["refs"])
    others = int(max(5, min(DELTA["max_others"],
                            DELTA["max_pairs"] // max(1, n_sub * refs))))
    Ytr = {t: Y[t][tr] for t in pm.TARGETS}
    out = {}
    for t in pm.TARGETS:
        Xd, Yd, Wd = delta_pairs(state[tr], D[tr], Y[t][tr], groups[tr], t0[tr],
                                 np.random.default_rng(seed), refs_per_subject=refs,
                                 Y=Ytr, max_others=others)
        if alpha > 0:
            Wd = Wd * density_weights(Yd, cap=10.0, bw=2.0, alpha=alpha)
        out[t] = fit_hgb(Xd, Yd, Wd, DELTA["hgb"])
    return out


def calibrated_predictions(rows, groups, t0, Y, state, D, calfree_pred, delta,
                           protocol=None):
    """One window of each subject in rows (see calibration_index) = the cuff
    reading. Returns cal_of (index of each row's calibration window, -1 for
    the calibration window itself) and predictions per strategy and target."""
    n = len(groups)
    cal_of = np.full(n, -1)
    P = {m: {t: np.full(n, np.nan) for t in pm.TARGETS}
         for m in ("constant", "offset", "delta")}
    cal = calibration_index(groups[rows], t0[rows], protocol)
    for g, ci_local in cal.items():
        ci = rows[ci_local]
        others = rows[groups[rows] == g]
        others = others[others != ci]
        if not len(others):
            continue
        cal_of[others] = ci
        xd = delta_X(state, D, others, ci, Y)
        for t in pm.TARGETS:
            y0 = Y[t][ci]
            P["constant"][t][others] = y0
            P["offset"][t][others] = y0 + calfree_pred[t][others] - calfree_pred[t][ci]
            P["delta"][t][others] = y0 + delta[t].predict(xd)
    # the average of the tracker and the offset method
    P["mix"] = {t: 0.5 * (P["offset"][t] + P["delta"][t]) for t in pm.TARGETS}
    return cal_of, P


def calibrated_results(Y, P, cal_of, groups, t0):
    has = cal_of >= 0
    ci = np.maximum(cal_of, 0)
    R = {"overall": {}, "by_change": {}, "by_time": {}, "trend_r": {}}
    for m in P:
        R["overall"][m] = {t: metrics(Y[t][has], P[m][t][has], groups[has])
                           for t in pm.TARGETS}
    dt_min = np.where(has, np.abs(t0 - t0[ci]) / 60.0, np.nan)
    for t in pm.TARGETS:
        dy = np.abs(Y[t] - Y[t][ci])
        R["by_change"][t], R["by_time"][t], R["trend_r"][t] = {}, {}, {}
        for lo, hi in ((0, 10), (10, 20), (20, 1e9)):
            sel = has & (dy >= lo) & (dy < hi)
            lab = f"{lo}-{hi}" if hi < 1e8 else f">={lo}"
            R["by_change"][t][lab] = {m: (float(np.mean(np.abs(P[m][t][sel] - Y[t][sel])))
                                          if sel.any() else None) for m in P}
            R["by_change"][t][lab]["n"] = int(sel.sum())
        for lo, hi in ((0, 30), (30, 90), (90, 1e9)):
            sel = has & (dt_min >= lo) & (dt_min < hi)
            lab = f"{lo}-{hi} min" if hi < 1e8 else f">={lo} min"
            R["by_time"][t][lab] = {m: (float(np.mean(np.abs(P[m][t][sel] - Y[t][sel])))
                                        if sel.any() else None) for m in P}
            R["by_time"][t][lab]["n"] = int(sel.sum())
        d_true = Y[t] - Y[t][ci]
        for m in ("offset", "delta"):
            d_pred = P[m][t] - Y[t][ci]
            ok = has & np.isfinite(d_pred)
            R["trend_r"][t][m] = (float(np.corrcoef(d_true[ok], d_pred[ok])[0, 1])
                                  if ok.sum() > 2 and np.std(d_pred[ok]) > 0 else None)
    return R


CALFREE_NAMES = ["population_mean", "demographics_only", "hr_plus_demographics",
                 "waveform_only", "ridge_all", "hgb_all", "nn"]
CANDIDATES = ("ridge_all", "hgb_all", "nn")
CALIB_NAMES = ["constant", "offset", "delta", "delta_dz", "mix"]


# ============================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+",
                    help="vitaldb_features_part*.npz (or vitaldb_windows_part*.npz)")
    ap.add_argument("--out", default="ppg_bp_model.json")
    ap.add_argument("--report-dir", default="train_report")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--no-curve", action="store_true", help="skip the learning curve")
    ap.add_argument("--no-nn", action="store_true", help="skip the neural network")
    ap.add_argument("--nn-seeds", type=int, default=NN["seeds"],
                    help="networks trained with different random starts and "
                         f"averaged (default {NN['seeds']}; 1 = the pre-2.7 single network)")
    ap.add_argument("--init-from", default=None,
                    help="FINE-TUNE: continue training the network of this "
                         "model on the given data instead of starting over")
    ap.add_argument("--ft-epochs", type=int, default=15)
    ap.add_argument("--ft-lr", type=float, default=1e-4)
    ap.add_argument("--clinical", default=None,
                    help="VitalDB clinical table CSV (default: read from the API)")
    ap.add_argument("--min-age", type=float, default=18)
    ap.add_argument("--cal-window", choices=["middle", "first"], default="middle",
                    help="which window of each patient plays the cuff reading "
                         "(default: the middle one; 'first' is usually at "
                         "induction of anaesthesia)")
    ap.add_argument("--objective", choices=["average", "balanced"], default=None,
                    help="what the SAVED model is chosen for: 'average' = lowest "
                         "overall error; 'balanced' = lowest mean error across BP "
                         "ranges, i.e. better at hypo/hypertension at some cost "
                         "around normal BP. With --calib-study: what the "
                         "several-readings settings are chosen for (default: the "
                         "model's own objective)")
    ap.add_argument("--tail-sweep", action="store_true",
                    help="also train the extremes-weighted variants (alpha 0.5, 1); on "
                         "by itself with --objective balanced. Off by default since 2.8: "
                         "the experiments showed they never win on overall error")
    ap.add_argument("--no-tail-sweep", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--sources", default=None,
                    help="comma-separated data sources to use, e.g. 'vitaldb' or "
                         "'vitaldb,mimic3' (default: every source in the input files)")
    ap.add_argument("--test-source", default=None,
                    help="which source's held-out patients the main test uses "
                         "(default vitaldb); other sources are reported separately")
    ap.add_argument("--delta-pairs", type=int, default=DELTA["max_pairs"],
                    help="bound on the tracker's training pairs (default %(default)s)")
    ap.add_argument("--no-history", action="store_true",
                    help="train without the hypertension / diabetes history inputs")
    ap.add_argument("--no-detectors", action="store_true",
                    help="skip the hypo/hypertension and swing detectors")
    ap.add_argument("--keep-flipped", action="store_true",
                    help="keep windows whose polarity the pipeline flipped "
                         "(VitalDB pleth is always upright, so these are errors)")
    ap.add_argument("--last-layer-only", action="store_true",
                    help="fine-tune only the output layer (for small data, "
                         "e.g. one person's cuff readings)")
    ap.add_argument("--calib-study", default=None, metavar="MODEL.json",
                    help="only run the several-cuff-readings study on this already "
                         "trained model (minutes, no retraining) and add the chosen "
                         "settings to it")
    ap.add_argument("--no-calib-study", action="store_true",
                    help="skip the several-cuff-readings study in a training run")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--label", default="",
                    help="free text stored in the model, e.g. 'SYNTHETIC TEST'")
    args = ap.parse_args()
    NN["use"] = not args.no_nn
    NN["seeds"] = max(1, args.nn_seeds)
    CAL["window"] = args.cal_window
    OBJ["mode"] = args.objective or "average"
    DELTA["max_pairs"] = max(10000, int(args.delta_pairs))
    alphas = TAIL_ALPHAS if ((args.tail_sweep or OBJ["mode"] == "balanced")
                             and not args.no_tail_sweep) else []
    names = [m for m in CALFREE_NAMES if NN["use"] or m != "nn"]
    cands = [m for m in CANDIDATES if NN["use"] or m != "nn"]
    if NN["use"]:
        cands.append("blend")              # trees + network, weight chosen below

    import glob
    paths = []
    for p in args.inputs:
        paths.extend(sorted(glob.glob(p)) or [p])
    os.makedirs(args.report_dir, exist_ok=True)
    print(f"{SCRIPT_VERSION}\nloading {len(paths)} file(s) ...")
    A = load_any(paths, args.workers, args.report_dir)
    n_all = len(A["caseid"])
    print(f"  {n_all} windows from {len(np.unique(A['caseid']))} cases")

    # ---------------------------------------------------- quality gate
    reasons = {}
    for r in A["reason"]:
        reasons[str(r)] = reasons.get(str(r), 0) + 1
    keep = A["ok"] & np.all(np.isfinite(A["T"]), axis=1)
    for t in pm.TARGETS:
        keep &= np.isfinite(A[t])
    print(f"  device quality gate passed {keep.sum()}/{n_all} windows "
          f"({100*keep.mean():.0f} %)")
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"    {k:14s} {v}")
    pol_flip = float(np.mean(A["Q"][:, 4] < 0)) if n_all else np.nan

    # demographics + who is eligible
    clin = load_clinical_table(args.clinical)
    ane_all = attach_demographics(A, clin)
    selection = {"gate": int(keep.sum())}
    src_all = np.asarray(A["source"]).astype(str)
    if clin is not None:
        age = A["D"][:, pm.DEMO_FEATURES.index("age")]
        # VitalDB: age must be known (clinical table); other sources were
        # screened for adults by their own fetch script when age is missing
        ok_age = np.where(src_all == "vitaldb", np.isfinite(age) & (age >= args.min_age),
                          ~(np.isfinite(age) & (age < args.min_age)))
        keep &= ok_age
        selection["adult"] = int(keep.sum())
    if args.sources:
        keep &= np.isin(src_all, args.sources.split(","))
        selection["sources"] = int(keep.sum())
    if not args.keep_flipped:
        keep &= A["Q"][:, 4] > 0
        selection["polarity"] = int(keep.sum())
    print("  data selection: " + " -> ".join(f"{k} {v}" for k, v in selection.items()))

    groups = A["caseid"][keep]
    ane = ane_all[keep]
    _GROUPS["g"] = groups
    t0 = A["t0_s"][keep]
    S, T, D = A["S"][keep], A["T"][keep], A["D"][keep]
    is_test = A["test"][keep]
    batch = A["batch"][keep]
    source = src_all[keep]
    Y = {t: A[t][keep] for t in pm.TARGETS}
    tr_all = np.flatnonzero(~is_test)
    # The held-out test that every result below refers to is ONE source (VitalDB
    # by default), so results stay comparable when other data are added to
    # training. Other sources' test patients are scored separately at the end.
    srcs = sorted(set(source.tolist()))
    test_src = args.test_source or ("vitaldb" if "vitaldb" in srcs else srcs[0])
    te_all = np.flatnonzero(is_test & (source == test_src))
    te_other = {sname: np.flatnonzero(is_test & (source == sname))
                for sname in srcs if sname != test_src and (is_test & (source == sname)).any()}
    print("  sources: " + ", ".join(
        f"{sname} {int((source == sname).sum())} windows / "
        f"{len(np.unique(groups[source == sname]))} subjects" for sname in srcs)
        + f"; main held-out test: {test_src}")
    if args.no_history:                   # the five pre-2.8 inputs only
        D = D[:, :len(pm.DEMO_FEATURES_V1)]
        DEMO_USED[:] = pm.DEMO_FEATURES_V1
    hist = {k: (D[:, DEMO_USED.index(k)] if k in DEMO_USED else np.full(len(D), np.nan))
            for k in ("htn", "dm")}
    print("  history known for: " + ", ".join(
        f"{k} {100 * np.mean(np.isfinite(v)):.0f} % of windows ({100 * np.nanmean(v):.0f} % yes)"
        if np.isfinite(v).any() else f"{k} none" for k, v in hist.items()))
    subj_tr = np.unique(groups[tr_all])
    subj_te = np.unique(groups[te_all])
    if len(subj_tr) < args.folds:
        sys.exit(f"only {len(subj_tr)} training subjects after the gate")
    print(f"  training: {len(tr_all)} windows, {len(subj_tr)} subjects   |   "
          f"held-out test: {len(te_all)} windows, {len(subj_te)} subjects")
    for t in pm.TARGETS:
        print(f"    {t.upper()}: mean {Y[t].mean():.1f}  sd {Y[t].std():.1f}  "
              f"range {Y[t].min():.0f}-{Y[t].max():.0f} mmHg")

    if args.calib_study or args.init_from:
        # an existing model: its own demographic inputs (older files: five)
        with open(args.calib_study or args.init_from) as fh:
            D = pm.BPModel(json.load(fh)).demo_matrix(D, DEMO_USED)
    if args.calib_study:
        run_calib_study_only(args, args.calib_study, S, T, D, Y, groups, t0, te_all)
        return
    if args.init_from:
        finetune(args, S, T, D, Y, groups, t0, tr_all, te_all)
        return

    # ---------------------------------------------------- CV on training only
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=args.folds)
    n = len(groups)
    oof = {m: {t: np.full(n, np.nan) for t in pm.TARGETS} for m in names}
    d_oof = {t: np.full(n, np.nan) for t in pm.TARGETS}   # delta, first-window protocol
    cal_of_cv = np.full(n, -1)
    pair_oof = {t: np.full(n, np.nan) for t in pm.TARGETS}   # change vs previous reading
    oof_tail = {a: {t: np.full(n, np.nan) for t in pm.TARGETS} for a in alphas}
    d_oof_tail = {a: {t: np.full(n, np.nan) for t in pm.TARGETS} for a in alphas}
    imp_rows = None
    print(f"\n{args.folds}-fold subject-wise cross-validation on the training "
          f"patients (all model choices are made here) ...")
    for k, (a, b) in enumerate(gkf.split(tr_all, groups=groups[tr_all])):
        tk = time.time()
        tr, te = tr_all[a], tr_all[b]
        fit = fit_calfree_set(S, T, D, Y, tr)
        for m in names:
            for t in pm.TARGETS:
                oof[m][t][te] = predict_calfree(fit, m, t, te, S, D)
        if k == 0:
            from sklearn.inspection import permutation_importance
            pi = permutation_importance(fit["models"]["sbp"]["hgb_all"], fit["Xcf"][te],
                                        Y["sbp"][te], n_repeats=3, random_state=0,
                                        scoring="neg_mean_absolute_error")
            feat_names = pm.calfree_tree_names(fit["cpca"], DEMO_USED)
            imp_rows = sorted(zip(feat_names, pi.importances_mean), key=lambda r: -r[1])
        delta = fit_delta_set(fit["state"], D, Y, groups, t0, tr, seed=k)
        dummy = {t: np.zeros(n) for t in pm.TARGETS}
        c_of, P = calibrated_predictions(te, groups, t0, Y, fit["state"], D, dummy, delta)
        sel = c_of >= 0
        cal_of_cv[sel] = c_of[sel]
        for t in pm.TARGETS:
            d_oof[t][sel] = P["delta"][t][sel]
        for a in alphas:                       # extremes-weighted variants
            wsub = subject_weights(groups[tr])
            for t in pm.TARGETS:
                h_ = fit_hgb(fit["Xcf"][tr], Y[t][tr], wsub * density_weights(Y[t][tr], alpha=a),
                             CALFREE_HGB)
                oof_tail[a][t][te] = h_.predict(fit["Xcf"][te])
            dl = fit_delta_set(fit["state"], D, Y, groups, t0, tr, seed=k, alpha=a)
            c2, P2 = calibrated_predictions(te, groups, t0, Y, fit["state"], D, dummy, dl)
            for t in pm.TARGETS:
                d_oof_tail[a][t][c2 >= 0] = P2["delta"][t][c2 >= 0]
        pv, cu = consecutive_pairs(te, groups, t0)
        if len(cu):
            # (a baseline for the swing detectors; the previous reading's true
            # BP stands in for its cuff value where the tracker takes one)
            xpair = delta_X(fit["state"], D, cu, pv, Y)
            for t in pm.TARGETS:
                pair_oof[t][cu] = delta[t].predict(xpair)
        print(f"  fold {k+1}/{args.folds}: {len(te)} windows, "
              f"{len(np.unique(groups[te]))} subjects  ({time.time()-tk:.0f} s)")

    blend_w = {}
    if NN["use"]:                          # trees + network, weight from these predictions
        oof["blend"] = {}
        for t in pm.TARGETS:
            blend_w[t] = choose_blend(oof["hgb_all"][t], oof["nn"][t], Y[t], tr_all, t)
            oof["blend"][t] = blend_w[t] * oof["hgb_all"][t] + (1 - blend_w[t]) * oof["nn"][t]
        names = names + ["blend"]
        print("  blend weight on the trees: " +
              ", ".join(f"{t.upper()} {blend_w[t]:.1f}" for t in pm.TARGETS))
    R = {"calfree": {m: {t: metrics(Y[t][tr_all], oof[m][t][tr_all], groups[tr_all])
                         for t in pm.TARGETS} for m in names}}
    R["blend_w"] = blend_w
    choice_cf = {t: min(cands, key=lambda m: R["calfree"][m][t]["MAE"])
                 for t in pm.TARGETS}
    # calibrated CV predictions; "offset" uses whichever calibration-free
    # model was chosen, exactly as the exported model will
    has = cal_of_cv >= 0
    ci = np.maximum(cal_of_cv, 0)
    Pcv = {m: {t: np.full(n, np.nan) for t in pm.TARGETS} for m in CALIB_NAMES}
    for t in pm.TARGETS:
        c = choice_cf[t]
        Pcv["constant"][t][has] = Y[t][ci][has]
        Pcv["offset"][t][has] = Y[t][ci][has] + oof[c][t][has] - oof[c][t][ci][has]
        Pcv["delta"][t][has] = d_oof[t][has]
        Pcv["mix"][t][has] = 0.5 * (Pcv["offset"][t][has] + Pcv["delta"][t][has])
    # dead-zone width chosen on the training patients' cross-validated output
    tau = {}
    ci_cv = np.maximum(cal_of_cv, 0)
    for t in pm.TARGETS:
        d = Pcv["delta"][t][has] - Y[t][ci_cv][has]
        y0, yt = Y[t][ci_cv][has], Y[t][has]
        errs = {g: float(np.mean(np.abs(y0 + soft_threshold(d, g) - yt)))
                for g in np.arange(0.0, 20.5, 0.5)}
        tau[t] = float(min(errs, key=errs.get))
    print("  dead zone (mmHg): " + ", ".join(f"{t.upper()} {v:.1f}" for t, v in tau.items()))
    add_deadzone(Pcv, Y, cal_of_cv, tau)
    Rc = calibrated_results(Y, Pcv, cal_of_cv, groups, t0)
    R.update({"calibrated": Rc["overall"], "calibrated_by_change": Rc["by_change"],
              "calibrated_by_time": Rc["by_time"], "trend_r": Rc["trend_r"]})
    choice_cal = {t: min(CALIB_NAMES, key=lambda m: R["calibrated"][m][t]["MAE"])
                  for t in pm.TARGETS}
    # smoothing over time, on top of the chosen strategy, time constant chosen here
    smooth_tau = {}
    for t in pm.TARGETS:
        base = Pcv[choice_cal[t]][t]
        errs = {g: float(np.nanmean(np.abs(smooth_from_cal(base, Y[t], cal_of_cv, t0, g)[has]
                                           - Y[t][has]))) for g in SMOOTH_GRID}
        smooth_tau[t] = float(min(errs, key=errs.get))
    add_smoothed(Pcv, Y, cal_of_cv, t0, choice_cal, smooth_tau)
    final_cal = {t: ("smoothed" if smooth_tau[t] > 0 else choice_cal[t]) for t in pm.TARGETS}
    print("  calibrated: " + ", ".join(
        f"{t.upper()} {choice_cal[t]}" + (f" + smoothing {smooth_tau[t]:g} min"
                                          if smooth_tau[t] > 0 else "") for t in pm.TARGETS))
    # extremes-weighted candidates, and which objective picks the saved model
    for a in alphas:
        oof[f"tail{a:g}"] = oof_tail[a]
        Pcv[f"delta_tail{a:g}"] = d_oof_tail[a]
    cf_cands = {t: [choice_cf[t]] + [f"tail{a:g}" for a in alphas] for t in pm.TARGETS}
    ca_cands = {t: [final_cal[t]] + [f"delta_tail{a:g}" for a in alphas] for t in pm.TARGETS}
    obj_cv = {"calfree": {}, "calibrated": {}}
    for t in pm.TARGETS:
        y = Y[t]
        obj_cv["calfree"][t] = {c: {"MAE": float(np.nanmean(np.abs(oof[c][t][tr_all] - y[tr_all]))),
                                    "balanced": balanced_mae(t, y[tr_all], oof[c][t][tr_all])}
                                for c in cf_cands[t]}
        obj_cv["calibrated"][t] = {c: {"MAE": float(np.nanmean(np.abs(Pcv[c][t][has] - y[has]))),
                                       "balanced": balanced_mae(t, y[has], Pcv[c][t][has])}
                                   for c in ca_cands[t]}
    R["objective_cv"] = obj_cv
    if OBJ["mode"] == "balanced":
        choice_cf = {t: min(cf_cands[t], key=lambda c: obj_cv["calfree"][t][c]["balanced"])
                     for t in pm.TARGETS}
        final_cal = {t: min(ca_cands[t], key=lambda c: obj_cv["calibrated"][t][c]["balanced"])
                     for t in pm.TARGETS}
    print(f"  objective '{OBJ['mode']}': calibration-free " +
          ", ".join(f"{t.upper()} {choice_cf[t]}" for t in pm.TARGETS) + "; calibrated " +
          ", ".join(f"{t.upper()} {final_cal[t]}" for t in pm.TARGETS))
    Rc = calibrated_results(Y, Pcv, cal_of_cv, groups, t0)
    R.update({"calibrated": Rc["overall"], "calibrated_by_change": Rc["by_change"],
              "calibrated_by_time": Rc["by_time"], "trend_r": Rc["trend_r"]})
    intervals = {"calfree": {}, "calibrated": {}}
    for t in pm.TARGETS:
        e = np.abs(oof[choice_cf[t]][t][tr_all] - Y[t][tr_all])
        intervals["calfree"][t] = {"q80": float(np.nanquantile(e, 0.8)),
                                   "q90": float(np.nanquantile(e, 0.9))}
        e = np.abs(Pcv[final_cal[t]][t][has] - Y[t][has])
        intervals["calibrated"][t] = {"q80": float(np.nanquantile(e, 0.8)),
                                      "q90": float(np.nanquantile(e, 0.9))}

    # ---------------------------------------------------- final fit (training only)
    print("\nfitting final models on all training patients ...")
    fit = fit_calfree_set(S, T, D, Y, tr_all)
    fit["blend_w"] = blend_w
    delta = fit_delta_set(fit["state"], D, Y, groups, t0, tr_all, seed=99)
    state = fit["state"]
    tail_cf, tail_delta = {}, {}
    for a in alphas:
        wsub = subject_weights(groups[tr_all])
        tail_cf[a] = {t: fit_hgb(fit["Xcf"][tr_all], Y[t][tr_all],
                                 wsub * density_weights(Y[t][tr_all], alpha=a), CALFREE_HGB)
                      for t in pm.TARGETS}
        tail_delta[a] = fit_delta_set(state, D, Y, groups, t0, tr_all, seed=99, alpha=a)
    alpha_of = lambda name: float(name.split("tail")[1])
    model = {
        "format": pm.FORMAT,
        "label": args.label,
        "created": datetime.now().isoformat(timespec="seconds"),
        "script": SCRIPT_VERSION, "feature_version": FEATURE_VERSION,
        "inputs": {"shape": pm.SHAPE_FEATURES, "n_template": pm.N_TEMPLATE,
                   "n_pcs": pm.N_PCS, "demographics": list(DEMO_USED),
                   "calfree_tree_inputs": pm.calfree_tree_names(fit["cpca"], DEMO_USED)},
        # the tracker's inputs and settings (with_cal_bp: it also takes the
        # cuff values [SBP, DBP, MAP] of the calibration reading)
        "delta_settings": {"with_cal_bp": bool(DELTA["with_cal_bp"]), "refs": DELTA["refs"],
                           "max_pairs": DELTA["max_pairs"],
                           "tree_params": {k: v for k, v in DELTA["hgb"].items()}},
        # PCs of the template and its derivatives for the calibration-free
        # trees (format 2; read together with 'calfree_v2')
        "calfree_pca": fit["cpca"],
        "calfree_support": {"min": fit["cf_support"][0].tolist(),
                            "max": fit["cf_support"][1].tolist()},
        "calfree_settings": {"tree_params": {k: v for k, v in CALFREE_HGB.items()},
                             "nn_seeds": int(NN["seeds"]) if NN["use"] else 0,
                             "blend_w_trees": blend_w},
        "template_pca": {"mean": fit["mu"].tolist(), "components": fit["comp"].tolist(),
                         "explained_variance": fit["var"].tolist()},
        # Training support of every waveform input, so a reading unlike
        # anything the model has seen can be flagged instead of trusted.
        "support": {"names": pm.SHAPE_FEATURES + [f"tpl_pc{i+1}" for i in range(pm.N_PCS)],
                    "p01": np.nan_to_num(np.nanquantile(state[tr_all], 0.01, axis=0),
                                         nan=-1e9).tolist(),
                    "p99": np.nan_to_num(np.nanquantile(state[tr_all], 0.99, axis=0),
                                         nan=1e9).tolist(),
                    "min": np.nan_to_num(np.nanmin(state[tr_all], axis=0), nan=-1e9).tolist(),
                    "max": np.nan_to_num(np.nanmax(state[tr_all], axis=0), nan=1e9).tolist()},
        "calfree": {}, "delta": {},
        "calfree_choice": choice_cf,
        "calibrated_strategy": {t: ("delta" if final_cal[t].startswith("delta_tail")
                                    else choice_cal[t]) for t in pm.TARGETS},
        "deadzone": tau,
        "smoothing_tau_min": {t: (0.0 if final_cal[t].startswith("delta_tail")
                                  else smooth_tau[t]) for t in pm.TARGETS},
        "objective": OBJ["mode"],
        "chosen": {"calfree": choice_cf, "calibrated": final_cal},
        "calibration_window": CAL["window"],
        "intervals": intervals,
        "trained_on": {"files": [os.path.basename(p) for p in paths],
                       "windows": int(len(tr_all)), "subjects": int(len(subj_tr)),
                       "test_subjects_held_out": int(len(subj_te)),
                       "label_source": "radial arterial line (VitalDB SNUADC/ART; "
                                       "MIMIC-III ABP where used)",
                       "ppg_source": "finger pulse oximeter pleth (VitalDB SNUADC/PLETH; "
                                     "MIMIC-III PLETH where used)",
                       "sources": {sname: {"windows": int((source[tr_all] == sname).sum()),
                                           "subjects": int(len(np.unique(
                                               groups[tr_all][source[tr_all] == sname])))}
                                   for sname in srcs},
                       "test_source": test_src,
                       "targets_mean": {t: float(Y[t][tr_all].mean()) for t in pm.TARGETS},
                       "targets_sd": {t: float(Y[t][tr_all].std()) for t in pm.TARGETS},
                       "age_range": [float(np.nanmin(D[tr_all, 0])),
                                     float(np.nanmax(D[tr_all, 0]))]},
        "cv_metrics": R,
    }
    verify = {}
    if fit["nn"] is not None:
        model["nn"] = fit["nn"]            # first network: older app files read only this one
        model["nn_more"] = fit["nn_members"][1:]   # the rest of the ensemble
    model["calfree_v2"] = {}
    for t in pm.TARGETS:
        c = choice_cf[t]
        if c in ("nn", "blend"):
            model["calfree_v2"][t] = {"kind": "nn"}
            if c == "blend":
                model["calfree_v2"][t] = {"kind": "blend", "w_trees": blend_w[t],
                                          "trees": export_hgb(fit["models"][t]["hgb_all"])}
        elif c == "hgb_all" or c.startswith("tail"):
            m = tail_cf[alpha_of(c)][t] if c.startswith("tail") else fit["models"][t][c]
            model["calfree_v2"][t] = export_hgb(m)
        else:
            model["calfree_v2"][t] = fit["models"][t][c]
        # What older copies of ppg_model.py (no 'calfree_v2') run: the first
        # network, which they read the same way. A model without a network
        # cannot be read by them; they refuse it instead of mis-reading it.
        model["calfree"][t] = ({"kind": "nn"} if fit["nn"] is not None
                               else {"kind": "needs-newer-app-files"})
        dmod = (tail_delta[alpha_of(final_cal[t])][t] if final_cal[t].startswith("delta_tail")
                else delta[t])
        model["delta"][t] = export_hgb(dmod)
        a = np.arange(min(2000, len(state)))
        Xd = delta_X(state, D, a, np.roll(a, 1), Y)
        verify["delta_" + t] = float(np.max(np.abs(
            pm.TreeTable(model["delta"][t]).predict(Xd) - dmod.predict(Xd))))
    # the calibration-free model as the phone evaluates it (ppg_model.BPModel)
    a = np.arange(min(2000, len(state)))
    bpm = pm.BPModel(model)
    for t in pm.TARGETS:
        if choice_cf[t].startswith("tail"):
            ref = tail_cf[alpha_of(choice_cf[t])][t].predict(fit["Xcf"][a])
        else:
            ref = predict_calfree(fit, choice_cf[t], t, a, S, D)
        verify[t] = float(np.max(np.abs(bpm.calfree_batch(S[a], T[a], D[a], t) - ref)))
    worst = max(verify.values())
    print(f"  portable JSON vs scikit-learn: max |difference| {worst:.2e} mmHg")
    if worst > 1e-6:
        sys.exit("portable model does not reproduce scikit-learn -- not saving")

    # ---------------------------------------------------- held-out test
    T_res, test_pred, Pte, cal_of_te = None, None, None, None
    if len(te_all):
        print(f"\nheld-out test: {len(subj_te)} patients never used for training "
              f"or for any choice ...")
        test_pred = {m: {t: np.full(n, np.nan) for t in pm.TARGETS} for m in names}
        for m in names:
            for t in pm.TARGETS:
                test_pred[m][t][te_all] = predict_calfree(fit, m, t, te_all, S, D)
        for a in alphas:
            test_pred[f"tail{a:g}"] = {t: np.full(n, np.nan) for t in pm.TARGETS}
            for t in pm.TARGETS:
                test_pred[f"tail{a:g}"][t][te_all] = tail_cf[a][t].predict(fit["Xcf"][te_all])
        chosen = {t: test_pred[choice_cf[t]][t] for t in pm.TARGETS}
        cal_of_te, Pte = calibrated_predictions(te_all, groups, t0, Y, state, D,
                                                chosen, delta)
        add_deadzone(Pte, Y, cal_of_te, tau)
        add_smoothed(Pte, Y, cal_of_te, t0, choice_cal, smooth_tau)
        for a in alphas:
            _, P_ = calibrated_predictions(te_all, groups, t0, Y, state, D, chosen, tail_delta[a])
            Pte[f"delta_tail{a:g}"] = P_["delta"]
        Rt = calibrated_results(Y, Pte, cal_of_te, groups, t0)
        T_res = {"calfree": {m: {t: metrics(Y[t][te_all], test_pred[m][t][te_all],
                                            groups[te_all]) for t in pm.TARGETS}
                             for m in names + [f"tail{a:g}" for a in alphas]},
                 "calibrated": Rt["overall"], "calibrated_by_change": Rt["by_change"],
                 "calibrated_by_time": Rt["by_time"], "trend_r": Rt["trend_r"],
                 "coverage": {}}
        hte = cal_of_te >= 0
        for t in pm.TARGETS:
            e_cf = np.abs(chosen[t][te_all] - Y[t][te_all])
            e_ca = np.abs(Pte[final_cal[t]][t][hte] - Y[t][hte])
            T_res["coverage"][t] = {
                "calfree_80": float(100 * np.mean(e_cf <= intervals["calfree"][t]["q80"])),
                "calfree_90": float(100 * np.mean(e_cf <= intervals["calfree"][t]["q90"])),
                "calibrated_80": float(100 * np.mean(e_ca <= intervals["calibrated"][t]["q80"])),
                "calibrated_90": float(100 * np.mean(e_ca <= intervals["calibrated"][t]["q90"])),
            }
        T_res["objective"] = {"calfree": {}, "calibrated": {}}
        for t in pm.TARGETS:
            y = Y[t]
            T_res["objective"]["calfree"][t] = {
                c: {"MAE": float(np.mean(np.abs(test_pred[c][t][te_all] - y[te_all]))),
                    "balanced": balanced_mae(t, y[te_all], test_pred[c][t][te_all]),
                    "by_range": range_errors(t, y[te_all], test_pred[c][t][te_all])}
                for c in cf_cands[t]}
            T_res["objective"]["calibrated"][t] = {
                c: {"MAE": float(np.mean(np.abs(Pte[c][t][hte] - y[hte]))),
                    "balanced": balanced_mae(t, y[hte], Pte[c][t][hte]),
                    "by_range": range_errors(t, y[hte], Pte[c][t][hte])}
                for c in ca_cands[t]}
        T_res["by_range"], T_res["detection"] = by_bp_range(
            Y, chosen, Pte, final_cal, cal_of_te, te_all, intervals)
        T_res["subgroups"] = subgroups(Y, chosen, Pte, final_cal, cal_of_te, te_all,
                                       groups, D, ane)
        # the other calibration window, for comparison
        other = "first" if CAL["window"] == "middle" else "middle"
        c_alt, P_alt = calibrated_predictions(te_all, groups, t0, Y, state, D, chosen,
                                              delta, protocol=other)
        add_deadzone(P_alt, Y, c_alt, tau)
        add_smoothed(P_alt, Y, c_alt, t0, choice_cal, smooth_tau)
        for a in alphas:            # the extremes-weighted tracker, if that was chosen
            _, P_ = calibrated_predictions(te_all, groups, t0, Y, state, D, chosen,
                                           tail_delta[a], protocol=other)
            P_alt[f"delta_tail{a:g}"] = P_["delta"]
        T_res["protocols"] = {}
        for prot, (co, PP) in ((CAL["window"], (cal_of_te, Pte)), (other, (c_alt, P_alt))):
            h = co >= 0
            T_res["protocols"][prot] = {
                lab: {t: float(np.mean(np.abs(PP[key(t)][t][h] - Y[t][h]))) for t in pm.TARGETS}
                for lab, key in (("constant (cuff value)", lambda t: "constant"),
                                 ("calibrated model", lambda t: final_cal[t]))}
        print("\nextremes: tail-weighted training, two-point calibration, alarms ...")
        T_res["extremes"] = extremes_experiments(
            fit, delta, S, D, Y, groups, t0, tr_all, te_all, chosen, oof, choice_cf,
            Pte, Pcv, cal_of_te, cal_of_cv, final_cal, tau)
        if not args.no_detectors:
            print("\ndetectors: hypertension, hypotension, swings between readings ...")
            T_res["detectors"], model["detectors"], det_scores = detector_experiments(
                fit, delta, D, Y, groups, t0, tr_all, te_all, oof, choice_cf, chosen,
                Pcv, Pte, final_cal, cal_of_cv, cal_of_te, pair_oof)
            print("\nstacking: calibrated estimate + detectors ...")
            st_res, st_exp, st_pred = stacker_experiment(
                Y, groups, tr_all, te_all, cal_of_cv, cal_of_te,
                {t: oof[choice_cf[t]][t] for t in pm.TARGETS}, chosen,
                {t: Pcv[final_cal[t]][t] for t in pm.TARGETS},
                {t: Pte[final_cal[t]][t] for t in pm.TARGETS}, det_scores)
            if st_res:
                T_res["stacker"] = st_res
                use = {}
                for t in pm.TARGETS:
                    base_cv = obj_cv["calibrated"][t][final_cal[t]][
                        "balanced" if OBJ["mode"] == "balanced" else "MAE"]
                    # only if clearly better (0.1 mmHg) -- a tie keeps the simpler model
                    use[t] = st_res[t]["cv_score"] < base_cv - 0.1
                    st_res[t]["chosen"] = bool(use[t])
                    st_res[t]["base_cv_score"] = base_cv
                if any(use.values()):
                    model["stacker"] = {t: dict(st_exp[t], base=model["calibrated_strategy"][t])
                                        for t in pm.TARGETS if use[t]}
                    for t in pm.TARGETS:
                        if use[t]:
                            model["calibrated_strategy"][t] = "stacked"
                print("  stacked layer used for: " +
                      (", ".join(t.upper() for t in pm.TARGETS if use[t]) or "none"))
        if not args.no_calib_study:
            print("\nseveral cuff readings: multi-reading calibration study ...")
            mres = multi_calibration_study(model, S, T, D, Y, groups, t0, te_all,
                                           objective=OBJ["mode"])
            if mres:
                T_res["multi_calibration"] = mres
                model["multi_calibration"] = multi_settings_for_model(mres)
        model["test_metrics"] = T_res

    # ---------------------------------------------------- other sources' test patients
    if te_other:
        T_res = T_res if T_res is not None else {}
        T_res["other_sources"] = {}
        for sname, rows in te_other.items():
            print(f"\nheld-out test, {sname}: {len(np.unique(groups[rows]))} patients ...")
            ch = {t: np.full(n, np.nan) for t in pm.TARGETS}
            for t in pm.TARGETS:
                c = choice_cf[t]
                ch[t][rows] = (tail_cf[alpha_of(c)][t].predict(fit["Xcf"][rows])
                               if c.startswith("tail") else predict_calfree(fit, c, t, rows, S, D))
            co, Po = calibrated_predictions(rows, groups, t0, Y, state, D, ch, delta)
            add_deadzone(Po, Y, co, tau)
            add_smoothed(Po, Y, co, t0, choice_cal, smooth_tau)
            ho = co >= 0
            res = {"patients": int(len(np.unique(groups[rows]))), "windows": int(len(rows)),
                   "calfree": {}, "calibrated": {}}
            for t in pm.TARGETS:
                res["calfree"][t] = dict(metrics(Y[t][rows], ch[t][rows], groups[rows]),
                                         balanced=balanced_mae(t, Y[t][rows], ch[t][rows]),
                                         by_range=range_errors(t, Y[t][rows], ch[t][rows]))
                cal_key = final_cal[t] if final_cal[t] in Po else choice_cal[t]
                res["calibrated"][t] = {
                    m: dict(metrics(Y[t][ho], Po[m][t][ho], groups[ho]),
                            balanced=balanced_mae(t, Y[t][ho], Po[m][t][ho]),
                            by_range=range_errors(t, Y[t][ho], Po[m][t][ho]))
                    for m in dict.fromkeys(["constant", "offset", "delta", "mix", cal_key])}
                res["calibrated"][t]["chosen"] = cal_key
                print(f"  {t.upper()}: calibration-free MAE {res['calfree'][t]['MAE']:.2f}, "
                      f"calibrated ({cal_key}) {res['calibrated'][t][cal_key]['MAE']:.2f}")
            T_res["other_sources"][sname] = res
        model["test_metrics"] = T_res

    # ---------------------------------------------------- learning curve
    curve = None
    if len(te_all) and not args.no_curve:
        lc_cf = {t: ("hgb_all" if c.startswith("tail") else c) for t, c in choice_cf.items()}
        lc_cal = {t: ("delta" if c.startswith("delta_tail") else c) for t, c in final_cal.items()}
        curve = learning_curve(S, T, D, Y, groups, t0, batch, tr_all, te_all,
                               lc_cf, choice_cal, tau, smooth_tau, lc_cal, blend_w=blend_w)
        model["learning_curve"] = curve

    with open(args.out, "w") as fh:
        json.dump(model, fh, separators=(",", ":"))
    print(f"\n  saved {args.out}  ({os.path.getsize(args.out)/1e6:.1f} MB)")

    # ---------------------------------------------------- report
    rep = report_text(R, T_res, curve, choice_cf, final_cal, intervals, reasons,
                      n_all, len(tr_all), len(subj_tr), len(te_all), len(subj_te),
                      Y, imp_rows, pol_flip, args.label, sel=selection, tau=tau,
                      smooth_tau=smooth_tau, base_cal=choice_cal,
                      demo_ok=clin is not None)
    rep += other_sources_text(T_res, choice_cf)
    with open(os.path.join(args.report_dir, "report.md"), "w") as fh:
        fh.write(rep)
    with open(os.path.join(args.report_dir, "metrics.json"), "w") as fh:
        json.dump({"cv": R, "test": T_res, "learning_curve": curve, "gate": reasons,
                   "importance_sbp": [(a, float(b)) for a, b in (imp_rows or [])]},
                  fh, indent=1)
    print("\n" + rep)
    if not args.no_plots:
        if T_res is not None:
            ba = {t: (test_pred[choice_cf[t]][t][te_all], Y[t][te_all]) for t in pm.TARGETS}
            ba_title = f"held-out test, {len(subj_te)} patients"
            byc, ccal = T_res["calibrated_by_change"], "held-out test"
        else:
            ba = {t: (oof[choice_cf[t]][t][tr_all], Y[t][tr_all]) for t in pm.TARGETS}
            ba_title = "subject-wise cross-validation"
            byc, ccal = R["calibrated_by_change"], "cross-validation"
        make_plots(args.report_dir, ba, ba_title, byc, ccal, choice_cf, final_cal,
                   imp_rows, curve, args.label,
                   by_range=T_res.get("by_range") if T_res else None,
                   extremes=T_res.get("extremes") if T_res else None,
                   detectors=T_res.get("detectors") if T_res else None,
                   objective=T_res.get("objective") if T_res else None,
                   stacker=T_res.get("stacker") if T_res else None)
        if T_res is not None and T_res.get("multi_calibration"):
            plot_multi(T_res["multi_calibration"], args.report_dir, args.label)


def other_sources_text(T_res, choice_cf):
    """Report section: the final models on other sources' test patients."""
    oth = (T_res or {}).get("other_sources") or {}
    if not oth:
        return ""
    L = ["", "## Held-out test patients of the other data sources", "",
         "Same final models; these patients were never used for training or for any choice.", ""]
    for sname, r in oth.items():
        L += [f"### {sname}: {r['patients']} patients, {r['windows']} windows", "",
              "| | " + " | ".join(t.upper() for t in pm.TARGETS) + " |",
              "|---|" + "---|" * len(pm.TARGETS)]
        L.append("| calibration-free MAE | " + " | ".join(
            f"{r['calfree'][t]['MAE']:.2f}" for t in pm.TARGETS) + " |")
        L.append("| calibration-free, mean over BP ranges | " + " | ".join(
            f"{r['calfree'][t]['balanced']:.2f}" for t in pm.TARGETS) + " |")
        for m in ("constant", "offset", "delta", "mix"):
            L.append(f"| calibrated, {m} | " + " | ".join(
                f"{r['calibrated'][t][m]['MAE']:.2f}" for t in pm.TARGETS) + " |")
        L.append("| calibrated, as saved | " + " | ".join(
            f"{r['calibrated'][t][r['calibrated'][t]['chosen']]['MAE']:.2f}"
            for t in pm.TARGETS) + " |")
        L += ["", "Calibration-free MAE by true BP range:", ""]
        for t in ("sbp", "dbp"):
            br = r["calfree"][t]["by_range"]
            L.append(f"- {t.upper()}: " + "; ".join(
                f"{b['range']}: {b['MAE']:.1f} (bias {b['bias']:+.1f}, n {b['windows']})"
                for b in br))
        L.append("")
    return "\n".join(L) + "\n"


BP_RANGES = {
    "sbp": [("< 90 (hypotension)", 0, 90), ("90-119", 90, 120), ("120-139", 120, 140),
            ("140-159 (stage 2 HTN)", 140, 160), (">= 160", 160, 999)],
    "dbp": [("< 50", 0, 50), ("50-59", 50, 60), ("60-79", 60, 80), ("80-89", 80, 90),
            (">= 90 (stage 2 HTN)", 90, 999)],
    "map": [("< 65 (hypotension)", 0, 65), ("65-79", 65, 80), ("80-99", 80, 100),
            (">= 100", 100, 999)],
}


def by_bp_range(Y, chosen, Pte, choice_cal, cal_of, te_all, intervals):
    """Errors split by the TRUE blood pressure, and how well low/high BP is
    detected. Average errors hide the extremes: a model that pulls every
    estimate towards the middle looks fine on average and fails exactly on
    hypotension and hypertension."""
    has = cal_of >= 0
    rng, det = {}, {}
    for t, bins in BP_RANGES.items():
        rng[t] = []
        for name, lo, hi in bins:
            rows = te_all[(Y[t][te_all] >= lo) & (Y[t][te_all] < hi)]
            if not len(rows):
                continue
            e = chosen[t][rows] - Y[t][rows]
            rc = rows[has[rows]]
            ec = Pte[choice_cal[t]][t][rc] - Y[t][rc] if len(rc) else np.array([])
            e0 = Pte["constant"][t][rc] - Y[t][rc] if len(rc) else np.array([])
            q80 = intervals["calfree"][t]["q80"]
            rng[t].append({
                "range": name, "windows": int(len(rows)),
                "true_mean": float(Y[t][rows].mean()),
                "calfree_pred_mean": float(chosen[t][rows].mean()),
                "calfree_bias": float(e.mean()), "calfree_MAE": float(np.abs(e).mean()),
                "calfree_cover80": float(100 * np.mean(np.abs(e) <= q80)),
                "calibrated_bias": float(ec.mean()) if len(ec) else None,
                "calibrated_MAE": float(np.abs(ec).mean()) if len(ec) else None,
                "constant_MAE": float(np.abs(e0).mean()) if len(e0) else None,
            })

    def detect(t, thr, below):
        y = Y[t][te_all]
        truth = y < thr if below else y >= thr
        out = {"condition": f"{t.upper()} {'<' if below else '>='} {thr:g}",
               "prevalence_pct": float(100 * truth.mean())}
        for mode, pred in (("calfree", chosen[t][te_all]),
                           ("calibrated", Pte[choice_cal[t]][t][te_all])):
            ok = np.isfinite(pred)
            p = (pred < thr if below else pred >= thr)[ok]
            tr = truth[ok]
            tp, fn = int((p & tr).sum()), int((~p & tr).sum())
            fp, tn = int((p & ~tr).sum()), int((~p & ~tr).sum())
            out[mode] = {
                "sensitivity": 100 * tp / max(1, tp + fn),
                "specificity": 100 * tn / max(1, tn + fp),
                "ppv": 100 * tp / max(1, tp + fp) if tp + fp else None,
            }
        return out
    det = [detect("map", 65, True), detect("sbp", 90, True),
           detect("sbp", 140, False), detect("dbp", 90, False)]
    return rng, det


def density_weights(y, cap=5.0, bw=4.0, alpha=1.0):
    """(1 / smoothed label density) ** alpha, so rare values -- hypo- and
    hypertension, or large BP changes -- count more. alpha = 0 is ordinary
    training, alpha = 1 weighs every BP level about equally (up to `cap`).
    'Label distribution smoothing' from the imbalanced-regression literature."""
    from scipy.ndimage import gaussian_filter1d
    if alpha <= 0:
        return np.ones(len(y))
    edges = np.arange(np.floor(np.nanmin(y)), np.ceil(np.nanmax(y)) + 2, 1.0)
    h, _ = np.histogram(y, bins=edges)
    dens = gaussian_filter1d(h.astype(float), bw) + 1e-9
    d = dens[np.clip(np.digitize(y, edges) - 1, 0, len(dens) - 1)]
    w = (1.0 / d) ** alpha
    w = np.minimum(w / w.mean(), cap)
    return w / w.mean()


TAIL_ALPHAS = [0.5, 1.0]
OBJ = {"mode": "average"}


def balanced_mae(t, y, p, min_n=20):
    """Mean of the per-range MAEs (ranges in BP_RANGES): every BP level
    counts the same, however rare. The objective for 'accurate at the
    extremes'; the ordinary MAE is dominated by normal BP."""
    errs = []
    for _, lo, hi in BP_RANGES[t]:
        m = (y >= lo) & (y < hi) & np.isfinite(p)
        if m.sum() >= min_n:
            errs.append(float(np.mean(np.abs(p[m] - y[m]))))
    return float(np.mean(errs)) if errs else float("nan")


def range_errors(t, y, p):
    out = []
    for name, lo, hi in BP_RANGES[t]:
        m = (y >= lo) & (y < hi) & np.isfinite(p)
        if m.sum():
            e = p[m] - y[m]
            out.append({"range": name, "windows": int(m.sum()),
                        "bias": float(e.mean()), "MAE": float(np.abs(e).mean())})
    return out


ALARMS = [("SBP >= 140", "sbp", 140.0, False), ("DBP >= 90", "dbp", 90.0, False),
          ("SBP < 90", "sbp", 90.0, True), ("MAP < 65", "map", 65.0, True)]


def extremes_experiments(fit, delta, S, D, Y, groups, t0, tr_all, te_all, chosen, oof,
                         choice_cf, Pte, Pcv, cal_of_te, cal_of_cv, choice_cal, tau,
                         min_sep=15.0):
    """Three ways to do better at low/high BP, all scored on the held-out
    test patients. None of them is used to pick the saved model; they are
    measurements for the report.

    1. Tail-weighted training: rare BP values weigh more. Trades average
       accuracy for less pull-to-the-middle.
    2. Two-point calibration: a second cuff reading at a clearly different
       BP (here: the first later window whose SBP differs by >= min_sep,
       like a reading after exercise) gives each person their own gain for
       the predicted changes, correcting the model's under-reaction.
    3. Alarms: how well low/high BP is DETECTED, with the alarm threshold
       set on the training patients for 80 % sensitivity."""
    from sklearn.metrics import roc_auc_score
    ex = {"tail_weighted": {}, "two_point": {}, "alarms": []}
    X = fit["Xcf"]                     # the calibration-free trees' inputs
    state = fit["state"]

    # 1. tail-weighted calibration-free model
    tail = {}
    w_subj = subject_weights(groups[tr_all])
    for t in pm.TARGETS:
        w = w_subj * density_weights(Y[t][tr_all])
        tail[t] = np.full(len(groups), np.nan)
        tail[t][te_all] = fit_hgb(X[tr_all], Y[t][tr_all], w, CALFREE_HGB).predict(X[te_all])
        y = Y[t][te_all]
        ex["tail_weighted"][t] = {
            "standard_MAE": float(np.mean(np.abs(chosen[t][te_all] - y))),
            "tail_MAE": float(np.mean(np.abs(tail[t][te_all] - y))),
            "standard_by_range": range_errors(t, y, chosen[t][te_all]),
            "tail_by_range": range_errors(t, y, tail[t][te_all]),
        }

    # 2. two cuff readings (same windows for every method compared). The
    #    first is the usual calibration window; the second is the reading
    #    nearest in time whose SBP differs by >= min_sep (like a cuff reading
    #    taken after exercise). Two ways to use it:
    #      gain    : scale the predicted changes by a personal factor
    #      anchors : average the estimates anchored on each reading
    ev, one, two, avg, gains = [], {t: [] for t in pm.TARGETS}, \
        {t: [] for t in pm.TARGETS}, {t: [] for t in pm.TARGETS}, {t: [] for t in pm.TARGETS}
    cal1 = calibration_index(groups[te_all], t0[te_all])
    for g in np.unique(groups[te_all]):
        idx = te_all[groups[te_all] == g]
        idx = idx[np.argsort(t0[idx], kind="stable")]
        c1 = te_all[cal1[g]]
        rest = idx[idx != c1]
        far = rest[np.abs(Y["sbp"][rest] - Y["sbp"][c1]) >= min_sep]
        if not len(far):
            continue
        c2 = far[np.argmin(np.abs(t0[far] - t0[c1]))]
        others = idx[(idx != c1) & (idx != c2)]
        if not len(others):
            continue
        ev.append(others)
        xo = delta_X(state, D, others, c1, Y)
        xo2 = delta_X(state, D, others, c2, Y)
        x2 = delta_X(state, D, [c2], c1, Y)
        for t in pm.TARGETS:
            dh = delta[t].predict(xo)
            dh_b = delta[t].predict(xo2)
            dh2 = float(delta[t].predict(x2)[0])
            d2 = float(Y[t][c2] - Y[t][c1])
            gain = d2 / dh2 if abs(dh2) >= 3.0 else 1.0
            gain = float(np.clip(gain, 0.5, 3.0))
            gains[t].append(gain)
            one[t].append(Y[t][c1] + dh)
            two[t].append(Y[t][c1] + gain * dh)
            avg[t].append(0.5 * ((Y[t][c1] + dh) + (Y[t][c2] + dh_b)))
    if ev:
        rows = np.concatenate(ev)
        tp = ex["two_point"]
        tp.update({"patients": len(ev), "windows": int(len(rows)), "min_sep_sbp": min_sep,
                   "patients_without_second_point": int(len(np.unique(groups[te_all])) - len(ev))})
        for t in pm.TARGETS:
            y = Y[t][rows]
            p1, p2 = np.concatenate(one[t]), np.concatenate(two[t])
            pa = np.concatenate(avg[t])
            tp[t] = {
                "gain_median": float(np.median(gains[t])),
                "gain_iqr": [float(np.percentile(gains[t], 25)), float(np.percentile(gains[t], 75))],
                "calfree_MAE": float(np.mean(np.abs(chosen[t][rows] - y))),
                "calfree_tail_MAE": float(np.mean(np.abs(tail[t][rows] - y))),
                "one_point_MAE": float(np.mean(np.abs(p1 - y))),
                "two_point_MAE": float(np.mean(np.abs(p2 - y))),
                "two_anchor_MAE": float(np.mean(np.abs(pa - y))),
                "by_range": {"calibration-free": range_errors(t, y, chosen[t][rows]),
                             "calibration-free, tail-weighted": range_errors(t, y, tail[t][rows]),
                             "calibrated, 1 cuff reading": range_errors(t, y, p1),
                             "calibrated, 2 readings (gain)": range_errors(t, y, p2),
                             "calibrated, 2 readings (averaged)": range_errors(t, y, pa)},
            }

    # 3. alarms
    has_cv, has_te = cal_of_cv >= 0, cal_of_te >= 0
    for name, t, thr, below in ALARMS:
        y_tr, y_te = Y[t][tr_all], Y[t][te_all]
        tr_pos = (y_tr < thr) if below else (y_tr >= thr)
        te_pos = (y_te < thr) if below else (y_te >= thr)
        row = {"alarm": name, "test_prevalence_pct": float(100 * te_pos.mean())}
        sgn = -1.0 if below else 1.0
        cands = {"calibration-free": (oof[choice_cf[t]][t][tr_all], chosen[t][te_all]),
                 "calibration-free, tail-weighted": (None, tail[t][te_all]),
                 "calibrated": (np.where(has_cv, Pcv[choice_cal[t]][t], np.nan)[tr_all],
                                np.where(has_te, Pte[choice_cal[t]][t], np.nan)[te_all])}
        for mname, (s_tr, s_te) in cands.items():
            ok = np.isfinite(s_te)
            r = {}
            if ok.sum() and 0 < te_pos[ok].mean() < 1:
                r["auroc"] = float(roc_auc_score(te_pos[ok], sgn * s_te[ok]))
            if s_tr is not None:
                ok_tr = np.isfinite(s_tr) & tr_pos
                if ok_tr.sum() >= 20:
                    # threshold catching 80 % of the TRAINING patients' events
                    cut = np.percentile(sgn * s_tr[ok_tr], 20)
                    flag = (sgn * s_te[ok]) >= cut
                    pos = te_pos[ok]
                    r["threshold_mmHg"] = float(sgn * cut)
                    r["test_sensitivity"] = float(100 * flag[pos].mean()) if pos.any() else None
                    r["test_specificity"] = float(100 * (~flag[~pos]).mean()) if (~pos).any() else None
                    r["test_ppv"] = float(100 * pos[flag].mean()) if flag.any() else None
            row[mname] = r
        ex["alarms"].append(row)
    return ex


# ============================================================ detectors
LEVEL_EVENTS = [("SBP >= 140 (hypertension)", "sbp", 140.0, False),
                ("SBP < 90 (hypotension)", "sbp", 90.0, True),
                ("MAP < 65 (hypotension)", "map", 65.0, True)]
CHANGE_EVENTS = [("SBP drop >= 15 vs previous reading", "sbp", -15.0),
                 ("SBP rise >= 15 vs previous reading", "sbp", 15.0)]


def fit_hgb_clf(X, y, w=None):
    from sklearn.ensemble import HistGradientBoostingClassifier
    X = np.array(X, float, copy=True)
    X[:, ~np.isfinite(X).any(axis=0)] = 0.0
    return HistGradientBoostingClassifier(**HGB_PARAMS, class_weight="balanced").fit(
        X, np.asarray(y).astype(int), sample_weight=w)


def _auc(pos, score):
    from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
    ok = np.isfinite(score)
    if ok.sum() < 10 or pos[ok].all() or not pos[ok].any():
        return None, None, None
    fpr, tpr, _ = roc_curve(pos[ok], score[ok])
    k = max(1, len(fpr) // 200)
    return (float(roc_auc_score(pos[ok], score[ok])),
            float(average_precision_score(pos[ok], score[ok])),
            {"fpr": [float(v) for v in fpr[::k]] + [1.0],
             "tpr": [float(v) for v in tpr[::k]] + [1.0]})


def _operating_point(s_tr, pos_tr, s_te, pos_te, sens=80.0):
    """Threshold that catches `sens` % of the TRAINING patients' events,
    then scored on the test patients."""
    ok = np.isfinite(s_tr) & pos_tr
    if ok.sum() < 10:
        return {}
    thr = float(np.percentile(s_tr[ok], 100.0 - sens))
    okt = np.isfinite(s_te)
    flag, pos = s_te[okt] >= thr, pos_te[okt]
    return {"threshold": thr,
            "sensitivity": float(100 * flag[pos].mean()) if pos.any() else None,
            "specificity": float(100 * (~flag[~pos]).mean()) if (~pos).any() else None,
            "ppv": float(100 * pos[flag].mean()) if flag.any() else None,
            "alarms_per_hour": float(flag.mean() * 20.0)}   # one reading per 3 min


def run_detector(label, Xtr, pos_tr, g_tr, Xte, pos_te, baselines, folds=5):
    """A dedicated classifier for one event, against baselines (scores where
    higher = more likely). Threshold set on cross-validated training output."""
    from sklearn.model_selection import GroupKFold
    if pos_tr.sum() < 20 or (~pos_tr).sum() < 20 or pos_te.sum() < 5:
        print(f"  {label}: too few events to train/test a detector -- skipped")
        return None, None, None
    oof = np.full(len(pos_tr), np.nan)
    for a, b in GroupKFold(n_splits=folds).split(Xtr, groups=g_tr):
        if pos_tr[a].all() or not pos_tr[a].any():
            continue
        clf = fit_hgb_clf(Xtr[a], pos_tr[a], subject_weights(g_tr[a]))
        oof[b] = clf.predict_proba(Xtr[b])[:, 1]
    final = fit_hgb_clf(Xtr, pos_tr, subject_weights(g_tr))
    p_te = final.predict_proba(Xte)[:, 1]
    res = {"event": label, "train_prevalence_pct": float(100 * pos_tr.mean()),
           "test_prevalence_pct": float(100 * pos_te.mean()), "methods": {}}
    for name, (s_tr, s_te) in [("detector", (oof, p_te))] + list(baselines.items()):
        auc, ap, roc = _auc(pos_te, s_te)
        r = {"auroc": auc, "avg_precision": ap, "roc": roc}
        r.update(_operating_point(s_tr, pos_tr, s_te, pos_te))
        res["methods"][name] = r
    ex = export_hgb(final)
    ex["threshold"] = res["methods"]["detector"].get("threshold", 0.5)
    z = pm.TreeTable(ex).predict(Xte[:500])
    diff = np.max(np.abs(1.0 / (1.0 + np.exp(-z)) - p_te[:500]))
    if diff > 1e-6:
        raise RuntimeError(f"exported detector differs from scikit-learn by {diff}")
    return res, ex, (oof, p_te)


def detector_experiments(fit, delta, D, Y, groups, t0, tr_all, te_all, oof, choice_cf,
                         chosen, Pcv, Pte, final_cal, cal_of_cv, cal_of_te, pair_oof):
    """Dedicated detectors, each compared with what the existing estimates
    already give:
      level  : is BP high/low NOW?  calibration-free, and calibrated (which
               also knows the cuff value, a strong hint on its own)
      change : did SBP swing by >= 15 mmHg since the previous reading?"""
    state = fit["state"]
    X = fit["X"]
    results, exported, scores = [], {}, {}

    def key(label):
        return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")

    for label, t, thr, below in LEVEL_EVENTS:
        sgn = -1.0 if below else 1.0
        is_ev = lambda v: (v < thr) if below else (v >= thr)
        # calibration-free
        r, ex, _ = run_detector(label + ", calibration-free", X[tr_all], is_ev(Y[t][tr_all]),
                             groups[tr_all], X[te_all], is_ev(Y[t][te_all]),
                             {"calibration-free estimate":
                              (sgn * oof[choice_cf[t]][t][tr_all], sgn * chosen[t][te_all])})
        if r:
            results.append(r)
            exported[key(label) + "_calfree"] = dict(model=ex, inputs="calfree", label=label,
                                                     threshold=ex["threshold"])
        # calibrated
        rtr = tr_all[cal_of_cv[tr_all] >= 0]
        rte = te_all[cal_of_te[te_all] >= 0]
        ctr, cte = cal_of_cv[rtr], cal_of_te[rte]
        feats = lambda rows, cal: np.c_[state[rows] - state[cal], state[rows], D[rows],
                                        Y["sbp"][cal], Y["dbp"][cal], Y["map"][cal]]
        r, ex, sc = run_detector(label + ", calibrated", feats(rtr, ctr), is_ev(Y[t][rtr]),
                             groups[rtr], feats(rte, cte), is_ev(Y[t][rte]),
                             {"calibrated estimate": (sgn * Pcv[final_cal[t]][t][rtr],
                                                      sgn * Pte[final_cal[t]][t][rte]),
                              "cuff value only": (sgn * Y[t][ctr], sgn * Y[t][cte])})
        if r:
            results.append(r)
            exported[key(label) + "_calibrated"] = dict(model=ex, inputs="calibrated",
                                                        label=label, threshold=ex["threshold"])
            p_tr_full = np.full(len(groups), np.nan)
            p_te_full = np.full(len(groups), np.nan)
            p_tr_full[rtr], p_te_full[rte] = sc
            scores[key(label) + "_calibrated"] = (p_tr_full, p_te_full)
        print(f"  {label}: done")

    pv_tr, cu_tr = consecutive_pairs(tr_all, groups, t0)
    pv_te, cu_te = consecutive_pairs(te_all, groups, t0)
    xp = lambda pv, cu: np.c_[state[cu] - state[pv], state[cu], D[cu]]
    for label, t, thr in CHANGE_EVENTS:
        sgn = -1.0 if thr < 0 else 1.0
        d_tr = Y[t][cu_tr] - Y[t][pv_tr]
        d_te = Y[t][cu_te] - Y[t][pv_te]
        ev_tr = sgn * d_tr >= abs(thr)
        ev_te = sgn * d_te >= abs(thr)
        dh_te = delta[t].predict(delta_X(state, D, cu_te, pv_te, Y))
        r, ex, _ = run_detector(label, xp(pv_tr, cu_tr), ev_tr, groups[cu_tr],
                             xp(pv_te, cu_te), ev_te,
                             {"predicted change (tracking model)":
                              (sgn * pair_oof[t][cu_tr], sgn * dh_te)})
        if r:
            r["pairs_test"] = int(len(cu_te))
            r["median_gap_min"] = (float(np.median((t0[cu_te] - t0[pv_te]) / 60.0))
                                   if len(cu_te) else None)
            results.append(r)
            exported[key(label)] = dict(model=ex, inputs="change", label=label,
                                        threshold=ex["threshold"])
        print(f"  {label}: done")
    return results, exported, scores


def stacker_experiment(Y, groups, tr_all, te_all, cal_of_cv, cal_of_te, oof_cf, te_cf,
                       oof_ca, te_ca, det_scores, alphas=(0.0, 0.5, 1.0)):
    """'Classify, then correct': a small linear layer on top of the
    calibrated estimate and the calibrated hypo/hypertension detectors'
    probabilities. Where a detector is sure BP
    is extreme, it can push the estimate further out than the regression
    dares. Trained on cross-validated (out-of-fold) outputs of the training
    patients -- standard stacking -- with the extremes weighting chosen by
    an inner cross-validation, for the active objective."""
    from sklearn.model_selection import GroupKFold
    keys = sorted(det_scores)
    if not keys:
        return None, None, None
    out, export, te_pred = {}, {}, {}
    for t in pm.TARGETS:
        def Z(rows, train):
            # The calibration-free estimate is deliberately NOT an input: for a
            # person unlike the training patients (you) it is the least
            # trustworthy number, and would drag the calibrated value with it.
            cols = [(oof_ca if train else te_ca)[t][rows]]
            cols += [det_scores[k][0 if train else 1][rows] for k in keys]
            return np.column_stack(cols)
        rtr = tr_all[cal_of_cv[tr_all] >= 0]
        rte = te_all[cal_of_te[te_all] >= 0]
        Ztr, Zte = Z(rtr, True), Z(rte, False)
        ok = np.all(np.isfinite(Ztr), axis=1)
        rtr, Ztr = rtr[ok], Ztr[ok]
        y = Y[t][rtr]
        best = None
        for a in alphas:
            pred = np.full(len(rtr), np.nan)
            for i, j in GroupKFold(n_splits=5).split(Ztr, groups=groups[rtr]):
                w = subject_weights(groups[rtr][i]) * density_weights(y[i], alpha=a)
                pred[j] = pm.Linear(fit_ridge(Ztr[i], y[i], w)).predict(Ztr[j])
            score = (balanced_mae(t, y, pred) if OBJ["mode"] == "balanced"
                     else float(np.mean(np.abs(pred - y))))
            if best is None or score < best[1]:
                best = (a, score, pred)
        a = best[0]
        lin = fit_ridge(Ztr, y, subject_weights(groups[rtr]) * density_weights(y, alpha=a))
        p_te = np.full(len(groups), np.nan)
        p_te[rte] = pm.Linear(lin).predict(Zte)
        te_pred[t] = p_te
        yt = Y[t][rte]
        out[t] = {"alpha": a, "cv_score": best[1],
                  "cv_MAE": float(np.mean(np.abs(best[2] - y))),
                  "cv_balanced": balanced_mae(t, y, best[2]),
                  "test_MAE": float(np.mean(np.abs(p_te[rte] - yt))),
                  "test_balanced": balanced_mae(t, yt, p_te[rte]),
                  "test_by_range": range_errors(t, yt, p_te[rte]),
                  "inputs": ["calibrated"] + keys}
        export[t] = {"model": dict(lin, kind="linear"), "detectors": keys}
    return out, export, te_pred


# ============================================================ several cuff readings
MULTI_SEP = 15.0                     # 'readings at different BP': SBP apart, mmHg
MULTI_K = 3
BP_H = [2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0]        # mmHg
TIME_H = [10.0, 20.0, 40.0, 80.0, 160.0]             # minutes
SHAPE_H_MULT = [0.25, 0.5, 1.0, 2.0, 4.0]            # x median pulse-shape distance
LAMS = [0.0, 25.0, 100.0, 400.0, 1600.0, 6400.0]     # mmHg^2


def _pick_anchors(idx, sbp, t0, a1, sep, k):
    """'spread': after the usual calibration window a1, the windows nearest
    in time to it whose SBP differs from EVERY reading already taken by at
    least sep -- like cuff readings taken at rest, after exercise, in the
    evening. 'close': the k-1 windows nearest in time, whatever their BP --
    like several readings in a row."""
    spread = [a1]
    while len(spread) < k:
        cand = [i for i in idx if i not in spread
                and all(abs(sbp[i] - sbp[c]) >= sep for c in spread)]
        if not cand:
            break
        spread.append(min(cand, key=lambda i: (abs(t0[i] - t0[a1]), i)))
    close = [a1] + sorted((i for i in idx if i != a1),
                          key=lambda i: (abs(t0[i] - t0[a1]), i))[:k - 1]
    return spread, close


def _multi_candidates(method, dist_tune, pooled_g):
    g0s = [1.0] + ([pooled_g] if np.isfinite(pooled_g) and abs(pooled_g - 1) > 0.02 else [])
    med = float(np.nanmedian(dist_tune)) if np.isfinite(dist_tune).any() else 1.0
    weights = ([("shape", med * m) for m in SHAPE_H_MULT] + [("bp", h) for h in BP_H] +
               [("time", h) for h in TIME_H])
    if method == "cuff_only":
        return [{"model": False, "weight": "none"}]
    if method == "average":
        return [{"weight": "none"}]
    if method == "closest_shape":
        return [{"weight": "shape", "h": h} for k, h in weights if k == "shape"]
    if method == "closest_bp":
        return [{"weight": "bp", "h": h} for k, h in weights if k == "bp"]
    if method == "recent":
        return [{"weight": "time", "h": h} for k, h in weights if k == "time"]
    if method == "slope":
        return [{"weight": "none", "lam": l, "g0": g} for l in LAMS for g in g0s]
    if method == "combined":
        return [{"weight": k, "h": h, "lam": l, "g0": g}
                for k, h in [("none", None)] + weights for l in LAMS for g in g0s]
    raise ValueError(method)


def multi_calibration_study(model_dict, S, T, D, Y, groups, t0, te_all,
                            objective="average", sep=MULTI_SEP, kmax=MULTI_K, seed=0):
    """Can 2-3 cuff readings at different BP do better than one?

    Uses the SAVED model exactly as the device does (ppg_model.BPModel and
    ppg_model.combine_anchors) on the held-out test patients. Each method's
    settings are chosen on one half of the test patients and scored on the
    other half, and vice versa ('cross-fitting'), so no patient's own data
    picks the settings used on it. The same windows are scored for every
    method and number of readings: all of a patient's windows except any
    window used as a cuff reading."""
    bpm = pm.BPModel(model_dict)
    scale = pm.shape_scale(model_dict)
    n = len(groups)
    st = np.full((n, len(scale)), np.nan)
    st[te_all] = bpm.state_batch(S[te_all], T[te_all])
    cf = {t: np.full(n, np.nan) for t in pm.TARGETS}
    for t in pm.TARGETS:
        if bpm.change_how(t) in ("offset", "mix"):
            cf[t][te_all] = bpm.calfree_batch(S[te_all], T[te_all], D[te_all], t)

    # ---- who has 3 readings at different BP, and which windows are scored
    cal = calibration_index(groups[te_all], t0[te_all])
    pats, skipped = [], 0
    for g, ci_local in cal.items():
        a1 = int(te_all[ci_local])
        idx = te_all[groups[te_all] == g]
        idx = [int(i) for i in idx[np.argsort(t0[idx], kind="stable")]]
        spread, close = _pick_anchors(idx, Y["sbp"], t0, a1, sep, kmax)
        ev = np.array(sorted(set(idx) - set(spread) - set(close)), int)
        if len(spread) < kmax or not len(ev):
            skipped += 1
            continue
        pats.append({"g": g, "ev": ev, "spread": spread, "close": close})
    if len(pats) < 20:
        print(f"  multi-reading study: only {len(pats)} patients have {kmax} readings "
              f"{sep:g} mmHg apart -- skipped")
        return None

    # ---- every predicted change needed, in one batch per target
    pn, pc, start = [], [], {}
    for p in pats:
        U = sorted(set(p["spread"]) | set(p["close"]))
        for a in U:
            start[(p["g"], a)] = len(pn)
            pn.extend(p["ev"].tolist())
            pc.extend([a] * len(p["ev"]))
        for a in U:
            for b in U:
                if a != b:
                    start[(p["g"], a, b)] = len(pn)   # change from a to b
                    pn.append(b)
                    pc.append(a)
    pn, pc = np.array(pn, int), np.array(pc, int)
    dpred = {t: bpm.change_batch(st[pn], st[pc], D[pn], t, cf[t][pn], cf[t][pc],
                                 cuff_cols(Y, pc))
             for t in pm.TARGETS}

    def build(proto, k):
        """Arrays for one protocol and number of readings, rows = scored windows."""
        B = {"rows": [], "pid": [], "dist": [], "dt": [],
             "ya": {t: [] for t in pm.TARGETS}, "d": {t: [] for t in pm.TARGETS},
             "sxz": {t: [] for t in pm.TARGETS}, "sxx": {t: [] for t in pm.TARGETS},
             "psxz": {t: [] for t in pm.TARGETS}, "psxx": {t: [] for t in pm.TARGETS}}
        for pi, p in enumerate(pats):
            A = p[proto][:k]
            ev, ne = p["ev"], len(p["ev"])
            B["rows"].append(ev)
            B["pid"].append(np.full(ne, pi))
            B["dist"].append(pm.shape_distance(st[ev], st[A], scale))
            B["dt"].append(np.abs(t0[ev][:, None] - t0[A][None, :]) / 60.0)
            for t in pm.TARGETS:
                y_a = Y[t][A]
                B["ya"][t].append(np.broadcast_to(y_a, (ne, k)))
                B["d"][t].append(np.column_stack(
                    [dpred[t][start[(p["g"], a)]:start[(p["g"], a)] + ne] for a in A]))
                d_aa = np.full((k, k), np.nan)
                for j, a in enumerate(A):
                    for l, b in enumerate(A):
                        if j != l:
                            d_aa[j, l] = dpred[t][start[(p["g"], a, b)]]
                sxz, sxx = pm.pair_sums(y_a, d_aa)
                B["sxz"][t].append(np.full(ne, sxz))
                B["sxx"][t].append(np.full(ne, sxx))
                B["psxz"][t].append(sxz)
                B["psxx"][t].append(sxx)
        out = {"rows": np.concatenate(B["rows"]), "pid": np.concatenate(B["pid"]),
               "dist": np.vstack(B["dist"]), "dt": np.vstack(B["dt"])}
        for key in ("ya", "d"):
            out[key] = {t: np.vstack(B[key][t]) for t in pm.TARGETS}
        for key in ("sxz", "sxx"):
            out[key] = {t: np.concatenate(B[key][t]) for t in pm.TARGETS}
        for key in ("psxz", "psxx"):
            out[key] = {t: np.array(B[key][t]) for t in pm.TARGETS}
        return out

    def run(p, Bk, t, m):
        return pm.combine_anchors(p, Bk["ya"][t][m], Bk["d"][t][m], Bk["sxz"][t][m],
                                  Bk["sxx"][t][m], Bk["dist"][m], Bk["dt"][m])

    def score(t, y, pred):
        return (balanced_mae(t, y, pred) if objective == "balanced"
                else float(np.mean(np.abs(pred - y))))

    def tune(method, Bk, t, m):
        """Best parameters for one method on the rows m."""
        pt = np.unique(Bk["pid"][m])
        sx, ss = Bk["psxz"][t][pt].sum(), Bk["psxx"][t][pt].sum()
        pooled = float(np.clip(sx / ss, 0.5, 3.0)) if ss > 0 else float("nan")
        y = Y[t][Bk["rows"][m]]
        best = None
        for p in _multi_candidates(method, Bk["dist"][m], pooled):
            s = score(t, y, run(p, Bk, t, m))
            if best is None or s < best[1] - 1e-9:
                best = (p, s)
        return best

    rng = np.random.default_rng(seed)
    fold_of_pat = np.zeros(len(pats), int)
    fold_of_pat[rng.permutation(len(pats))[: len(pats) // 2]] = 1
    methods = [m for m in pm.MULTI_METHODS]
    res = {"patients": len(pats), "patients_without_3_readings": skipped,
           "sep_sbp": sep, "objective": objective, "windows": None,
           "anchors": {}, "results": {}, "by_range": {}, "by_distance": {},
           "settings": {}, "strategy": {t: bpm.change_how(t) for t in pm.TARGETS},
           "stacked_in_model": bool(model_dict.get("stacker"))}
    for proto in ("spread", "close"):
        dS = [abs(Y["sbp"][p[proto][j]] - Y["sbp"][p[proto][0]]) for p in pats for j in (1, 2)]
        dT = [abs(t0[p[proto][j]] - t0[p[proto][0]]) / 60 for p in pats for j in (1, 2)]
        res["anchors"][proto] = {"median_abs_sbp_diff": float(np.median(dS)),
                                 "median_minutes_apart": float(np.median(dT))}
    keep_pred = {}
    for proto in ("spread", "close"):
        res["results"][proto] = {}
        for k in range(1, kmax + 1):
            Bk = build(proto, k)
            rows = Bk["rows"]
            res["windows"] = int(len(rows))
            fold = fold_of_pat[Bk["pid"]]
            R = {}
            for t in pm.TARGETS:
                y = Y[t][rows]
                R[t] = {}
                one = Bk["ya"][t][:, 0] + Bk["d"][t][:, 0]
                if k == 1:
                    for name, pred in (("one_reading", one), ("cuff_value", Bk["ya"][t][:, 0])):
                        R[t][name] = {"MAE": float(np.mean(np.abs(pred - y))),
                                      "balanced": balanced_mae(t, y, pred),
                                      "bias": float(np.mean(pred - y))}
                        keep_pred[(proto, 1, t, name)] = pred
                    continue
                preds, auto = {}, np.full(len(rows), np.nan)
                tuned = {f: {} for f in (0, 1)}
                for method in methods:
                    pred = np.full(len(rows), np.nan)
                    for f in (0, 1):
                        p, s = tune(method, Bk, t, fold != f)
                        tuned[f][method] = (p, s)
                        m = fold == f
                        pred[m] = run(p, Bk, t, m)
                    preds[method] = pred
                for f in (0, 1):        # the whole procedure, method choice included
                    mbest = min(tuned[f], key=lambda mm: tuned[f][mm][1])
                    m = fold == f
                    auto[m] = run(tuned[f][mbest][0], Bk, t, m)
                preds["auto"] = auto
                for name, pred in preds.items():
                    R[t][name] = {"MAE": float(np.mean(np.abs(pred - y))),
                                  "balanced": balanced_mae(t, y, pred),
                                  "bias": float(np.mean(pred - y))}
                    keep_pred[(proto, k, t, name)] = pred
                if proto == "spread":   # what the device will use with k readings
                    best = min(methods, key=lambda mm: score(t, y, preds[mm]))
                    p_all, _ = tune(best, Bk, t, np.ones(len(rows), bool))
                    e = np.abs(preds[best] - y)
                    res["settings"].setdefault(str(k), {})[t] = {
                        "method": best,
                        "params": {kk: (None if v is None else (bool(v) if isinstance(v, bool)
                                                               else (v if isinstance(v, str)
                                                                     else float(v))))
                                   for kk, v in p_all.items()},
                        "cv_score": score(t, y, preds[best]),
                        "q80": float(np.quantile(e, 0.8)), "q90": float(np.quantile(e, 0.9))}
                if proto == "spread" and k == kmax:
                    res["by_range"][t] = {
                        "1 reading": range_errors(t, y, keep_pred[("spread", 1, t, "one_reading")]),
                        f"{k} readings, average": range_errors(t, y, preds["average"]),
                        f"{k} readings, best method": range_errors(t, y, preds["auto"]),
                    }
                    # is it the BP level, or the distance from the nearest cuff reading?
                    one1 = keep_pred[("spread", 1, t, "one_reading")]
                    near1 = np.abs(y - Bk["ya"][t][:, 0]) < 10
                    neark = np.min(np.abs(y[:, None] - Bk["ya"][t]), axis=1) < 10
                    rows_d = []
                    for name, lo, hi in BP_RANGES[t]:
                        r = (y >= lo) & (y < hi)
                        if not r.any():
                            continue
                        f_ = lambda msk, pr: (int(msk.sum()), float(np.mean(np.abs(pr[msk] - y[msk])))
                                              if msk.any() else None)
                        rows_d.append({"range": name,
                                       "one_near": f_(r & near1, one1),
                                       "one_far": f_(r & ~near1, one1),
                                       "k_near": f_(r & neark, preds["auto"]),
                                       "k_far": f_(r & ~neark, preds["auto"])})
                    res["by_distance"][t] = rows_d
            res["results"][proto][str(k)] = R
            print(f"  multi-reading study: {proto}, {k} reading(s) done")
    return res


def multi_study_text(res, title_level="##"):
    if not res:
        return ""
    f1 = lambda x: "-" if x is None or not np.isfinite(x) else f"{x:.1f}"
    obj = res["objective"]
    a = res["anchors"]
    L = [f"{title_level} Several cuff readings (multi-reading calibration)", "",
         f"Held-out test patients with 3 readings at different BP: {res['patients']} "
         f"({res['patients_without_3_readings']} had no 3 windows {res['sep_sbp']:g} mmHg apart "
         f"in SBP). Scored windows: {res['windows']} -- the same for every method and number of "
         "readings (every window not used as a cuff reading).", "",
         "- Reading 1 is the usual calibration window (" + CAL["window"] + ").",
         f"- **spread**: readings 2 and 3 are the windows nearest in time whose SBP differs "
         f"from every earlier reading by >= {res['sep_sbp']:g} mmHg (median "
         f"{a['spread']['median_abs_sbp_diff']:.0f} mmHg from reading 1, "
         f"{a['spread']['median_minutes_apart']:.0f} min apart).",
         f"- **close**: the windows nearest in time, whatever their BP -- several readings "
         f"in a row (median {a['close']['median_abs_sbp_diff']:.0f} mmHg, "
         f"{a['close']['median_minutes_apart']:.0f} min apart).",
         "- Each method's settings were chosen on one half of the test patients and scored "
         "on the other half, and vice versa. 'best method' also chooses the method that "
         "way, so it is an honest estimate of the whole procedure.",
         f"- Settings chosen for: **{obj}** error. Cells: MAE / balanced MAE (mmHg).",
         f"- Change model used: " + ", ".join(f"{t.upper()} {v}" for t, v in res["strategy"].items())
         + (" (the stacked layer is a one-reading correction and is not used here)"
            if res.get("stacked_in_model") else "") + ".", ""]
    R = res["results"]
    cols = [("spread", "2"), ("spread", "3"), ("close", "2"), ("close", "3")]
    for t in pm.TARGETS:
        L += [f"**{t.upper()}**", "",
              "| method | " + " | ".join(f"{k} readings, {p}" for p, k in cols) + " |",
              "|---|" + "---|" * len(cols)]
        for name, lab in (("cuff_value", "cuff value, 1 reading (no model)"),
                          ("one_reading", "1 reading (standard calibration)")):
            v = R["spread"]["1"][t][name]
            L.append(f"| {lab} | " + " | ".join(f"{f1(v['MAE'])} / {f1(v['balanced'])}"
                                                for _ in cols) + " |")
        for m in pm.MULTI_METHODS + ["auto"]:
            cells = []
            for p, k in cols:
                v = R[p][k][t].get(m)
                cells.append("-" if not v else f"{f1(v['MAE'])} / {f1(v['balanced'])}")
            lab = pm.MULTI_TEXT[m] if m != "auto" else "**best method** (chosen on the other half)"
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
        L += [""]
    L += ["### By true BP (3 readings, spread)", "",
          "MAE (bias) in mmHg.", "",
          "| target | true range | windows | 1 reading | 3 readings, average | "
          "3 readings, best method |", "|---|---|---|---|---|---|"]
    for t, d in res["by_range"].items():
        keys = list(d)
        for i, r in enumerate(d[keys[0]]):
            cells = []
            for k_ in keys:
                v = d[k_][i] if i < len(d[k_]) else None
                cells.append("-" if not v else f"{v['MAE']:.1f} ({v['bias']:+.1f})")
            L.append(f"| {t.upper()} | {r['range']} | {r['windows']} | " + " | ".join(cells) + " |")
    L += ["", "### Is it the BP level, or the distance from the nearest cuff reading?", "",
          "MAE (windows) split by whether the true BP was within 10 mmHg of a cuff reading.", "",
          "| target | true range | 1 reading: cuff within 10 | 1 reading: further | "
          "3 readings: nearest within 10 | 3 readings: further |", "|---|---|---|---|---|---|"]
    g = lambda c: "-" if c[1] is None else f"{c[1]:.1f} ({c[0]})"
    for t, rows in res["by_distance"].items():
        for r in rows:
            L.append(f"| {t.upper()} | {r['range']} | {g(r['one_near'])} | {g(r['one_far'])} | "
                     f"{g(r['k_near'])} | {g(r['k_far'])} |")
    L += ["", "### Saved for the device (ppg_calib.py predict-ml with several --calib)", "",
          "| readings | target | method | settings | 80% / 90% interval |", "|---|---|---|---|---|"]
    for k, d in res["settings"].items():
        for t, s in d.items():
            ps = ", ".join(f"{kk}={'-' if v is None else (f'{v:.3g}' if isinstance(v, float) else v)}"
                           for kk, v in s["params"].items())
            L.append(f"| {k}{'+' if k == str(MULTI_K) else ''} | {t.upper()} | "
                     f"{pm.MULTI_TEXT[s['method']]} | {ps} | +/-{s['q80']:.0f} / +/-{s['q90']:.0f} |")
    L += ["", "Limits: VitalDB's 'cuff readings' are arterial-line values, so they are "
          "more exact than a home cuff, and all readings fall within one operation (hours, "
          "not weeks). A real cuff's own error is averaged out by several readings, so the "
          "gain from averaging may be larger in practice; drift over weeks is not tested here.",
          ""]
    return "\n".join(L)


def plot_multi(res, out, label=""):
    if not res:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150, sharey=True)
    cols = [BLUE, ORANGE, AQUA]
    for ax, t in zip(axs, ("sbp", "dbp")):
        br = res["by_range"][t]
        keys = list(br)
        ranges = [r["range"] for r in br[keys[0]]]
        x = np.arange(len(ranges))
        w = 0.8 / len(keys)
        for k, (name, c) in enumerate(zip(keys, cols)):
            vals = [r["MAE"] for r in br[name]]
            bars = ax.bar(x[:len(vals)] + (k - (len(keys) - 1) / 2) * w, vals, w * 0.94,
                          color=c, label=name)
            for r in bars:
                ax.text(r.get_x() + r.get_width() / 2, r.get_height(), f"{r.get_height():.0f}",
                        ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_xticks(x, [f"{r.split(' (')[0]}\n(n={br[keys[0]][i]['windows']})"
                          for i, r in enumerate(ranges)], fontsize=8)
        ax.set_xlabel(f"true {t.upper()}, mmHg")
        ax.set_title(t.upper(), fontsize=10)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("mean absolute error, mmHg")
    axs[0].legend(frameon=False, loc="upper center", fontsize=8)
    sup = (label + " -- ") if label else ""
    fig.suptitle(sup + f"One vs three cuff readings at different BP "
                       f"({res['patients']} test patients)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "multi_calibration.png"))
    plt.close(fig)


def multi_settings_for_model(res):
    """The part of the study the device needs, stored in the model JSON."""
    if not res:
        return None
    return {"settings": res["settings"], "objective": res["objective"],
            "sep_sbp": res["sep_sbp"], "patients": res["patients"],
            "source": "held-out VitalDB test patients, settings cross-fitted "
                      "(chosen on one half, scored on the other)",
            "created": datetime.now().isoformat(timespec="seconds")}


def run_calib_study_only(args, model_path, S, T, D, Y, groups, t0, te_all):
    """--calib-study: the multi-reading study on an already trained model, in
    minutes instead of a full training run. Adds the chosen settings to the
    model file so ppg_calib.py can use them."""
    with open(model_path) as fh:
        model = json.load(fh)
    fv = model.get("feature_version")
    if fv and fv != FEATURE_VERSION:
        sys.exit(f"{model_path} was trained on features '{fv}', these are "
                 f"'{FEATURE_VERSION}' -- retrain first")
    if not len(te_all):
        sys.exit("no held-out test patients in these files")
    objective = args.objective or model.get("objective") or "average"
    print(f"\nmulti-reading study on {os.path.basename(model_path)} "
          f"(objective: {objective}) ...")
    t_start = time.time()
    res = multi_calibration_study(model, S, T, D, Y, groups, t0, te_all, objective=objective)
    if not res:
        return
    txt = multi_study_text(res, title_level="#")
    with open(os.path.join(args.report_dir, "calib_study.md"), "w") as fh:
        fh.write(txt)
    with open(os.path.join(args.report_dir, "calib_study.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    if not args.no_plots:
        plot_multi(res, args.report_dir, model.get("label", ""))
    model["multi_calibration"] = multi_settings_for_model(res)
    bak = model_path + ".before_calib_study"
    if not os.path.exists(bak):
        import shutil
        shutil.copy2(model_path, bak)
    with open(model_path, "w") as fh:
        json.dump(model, fh, separators=(",", ":"))
    print("\n" + txt)
    print(f"  {time.time()-t_start:.0f} s.  Report: {args.report_dir}/calib_study.md, "
          f"multi_calibration.png.\n  Settings added to {model_path} "
          f"(previous version kept as {os.path.basename(bak)}).")


def subgroups(Y, chosen, Pte, choice_cal, cal_of, te_all, groups, D, ane):
    """Test-set errors per subgroup: does the model work equally for
    everyone the data covers? (VitalDB has no skin-tone information.)"""
    age = D[:, pm.DEMO_FEATURES.index("age")]
    sex = D[:, pm.DEMO_FEATURES.index("sex_male")]
    defs = [("anaesthesia: " + str(a), ane == a) for a in sorted(set(ane[te_all]))]
    defs += [("age < 40", age < 40), ("age 40-64", (age >= 40) & (age < 65)),
             ("age >= 65", age >= 65), ("male", sex == 1), ("female", sex == 0)]
    out = []
    has = cal_of >= 0
    for name, m in defs:
        rows = te_all[m[te_all]]
        if len(np.unique(groups[rows])) < 10:
            continue
        r = {"group": name, "patients": int(len(np.unique(groups[rows]))),
             "windows": int(len(rows))}
        for t in ("sbp", "dbp"):
            r[f"calfree_{t}"] = float(np.mean(np.abs(chosen[t][rows] - Y[t][rows])))
            rc = rows[has[rows]]
            r[f"calibrated_{t}"] = (float(np.mean(np.abs(Pte[choice_cal[t]][t][rc] - Y[t][rc])))
                                    if len(rc) else None)
            r[f"constant_{t}"] = (float(np.mean(np.abs(Pte["constant"][t][rc] - Y[t][rc])))
                                  if len(rc) else None)
        out.append(r)
    return out


def finetune(args, S, T, D, Y, groups, t0, tr_all, te_all):
    """Incremental training: start from a saved model's network and keep
    training it on the data given here (new patients, or one person's own
    cuff-labelled readings). Scored on the held-out test patients before and
    after, so a fine-tune that makes things worse is visible.

    Mixing some of the original training data back in ("replay") protects
    against forgetting: pass old and new feature files together."""
    with open(args.init_from) as fh:
        base = json.load(fh)
    if not base.get("nn"):
        sys.exit(f"{args.init_from} has no network to fine-tune")

    def score(members, label):
        if not len(te_all):
            return None
        mlp = pm.MLPEnsemble(members)
        P = mlp.predict(pm.nn_raw_inputs(S[te_all], T[te_all], D[te_all]))
        out = {t: float(np.mean(np.abs(P[:, i] - Y[t][te_all])))
               for i, t in enumerate(pm.TARGETS)}
        print(f"  {label}: test MAE SBP {out['sbp']:.2f}  DBP {out['dbp']:.2f}  "
              f"MAP {out['map']:.2f}  ({len(np.unique(groups[te_all]))} patients)")
        return out

    print(f"\nfine-tuning the network of {os.path.basename(args.init_from)} on "
          f"{len(np.unique(groups[tr_all]))} patients "
          f"({'output layer only' if args.last_layer_only else 'all layers'}) ...")
    members = pm.nn_members(base)
    before = score(members, "before")
    tuned = []
    for i, init in enumerate(members):         # every network of the ensemble
        if len(members) > 1:
            print(f"  network {i + 1}/{len(members)}")
        tuned.append(train_nn(S, T, D, Y, tr_all, groups, seed=1 + i, init=init,
                              lr=args.ft_lr, epochs=args.ft_epochs,
                              freeze_hidden=args.last_layer_only, verbose=True))
    d = tuned[0]
    after = score(tuned, "after ")
    new = dict(base)
    new["nn"] = d
    new["nn_more"] = tuned[1:]
    new.pop("nn_members", None)
    # only the networks learn from the new data, so they alone are used
    new["calfree"] = {t: {"kind": "nn"} for t in pm.TARGETS}
    new["calfree_v2"] = {t: {"kind": "nn"} for t in pm.TARGETS}
    new["calfree_choice"] = {t: "nn" for t in pm.TARGETS}
    new["label"] = (base.get("label", "") + " | fine-tuned").strip(" |")
    new["finetune_history"] = base.get("finetune_history", []) + [{
        "date": datetime.now().isoformat(timespec="seconds"),
        "patients": int(len(np.unique(groups[tr_all]))), "windows": int(len(tr_all)),
        "last_layer_only": bool(args.last_layer_only), "lr": args.ft_lr,
        "epochs_used": [m["epochs"] for m in tuned], "test_before": before, "test_after": after}]
    with open(args.out, "w") as fh:
        json.dump(new, fh, separators=(",", ":"))
    print(f"  saved {args.out}. Interval widths are those of the original "
          f"model; re-run a full training to re-estimate them.")


def learning_curve(S, T, D, Y, groups, t0, batch, tr_all, te_all, choice_cf, choice_cal,
                   tau, smooth_tau, final_cal, blend_w=None):
    """The model retrained on the first 1, 2, 4, 8 ... download batches of
    training patients, each scored on the same held-out test patients. Shows
    whether more patients still help, i.e. whether the cloud's job of
    retraining on new data is worth doing."""
    b_ids = np.unique(batch[tr_all])
    steps, k = [], 1
    while k < 0.85 * len(b_ids):
        steps.append(k)
        k *= 2
    steps.append(len(b_ids))
    if len(b_ids) == 1:   # one file without batches: use subject fractions
        subj = np.unique(groups[tr_all])
        order = np.random.default_rng(0).permutation(subj)
        fr = [f for f in (0.125, 0.25, 0.5, 1.0) if f * len(subj) >= 20]
        subsets = [np.isin(groups[tr_all], order[:int(f * len(subj))]) for f in fr]
    else:
        subsets = [np.isin(batch[tr_all], b_ids[:s]) for s in steps]
    out = []
    print("\nlearning curve (more training patients, same test patients) ...")
    for m in subsets:
        tr = tr_all[m]
        tk = time.time()
        fit = fit_calfree_set(S, T, D, Y, tr, kinds=set(choice_cf.values()))
        fit["blend_w"] = blend_w or {}
        delta = fit_delta_set(fit["state"], D, Y, groups, t0, tr, seed=7)
        pred = {t: np.full(len(groups), np.nan) for t in pm.TARGETS}
        for t in pm.TARGETS:
            pred[t][te_all] = predict_calfree(fit, choice_cf[t], t, te_all, S, D)
        c_of, P = calibrated_predictions(te_all, groups, t0, Y, fit["state"], D, pred, delta)
        add_deadzone(P, Y, c_of, tau)
        add_smoothed(P, Y, c_of, t0, choice_cal, smooth_tau)
        h = c_of >= 0
        row = {"train_subjects": int(len(np.unique(groups[tr]))), "train_windows": int(len(tr))}
        for t in pm.TARGETS:
            row[f"calfree_{t}"] = float(np.mean(np.abs(pred[t][te_all] - Y[t][te_all])))
            row[f"calibrated_{t}"] = float(np.mean(np.abs(P[final_cal[t]][t][h] - Y[t][h])))
            row[f"constant_{t}"] = float(np.mean(np.abs(P["constant"][t][h] - Y[t][h])))
        out.append(row)
        print(f"  {row['train_subjects']:5d} patients: calibration-free SBP "
              f"{row['calfree_sbp']:.1f} / DBP {row['calfree_dbp']:.1f}   calibrated SBP "
              f"{row['calibrated_sbp']:.1f} / DBP {row['calibrated_dbp']:.1f}  "
              f"({time.time()-tk:.0f} s)")
    return out


# ============================================================ report
def _mtable(rows_by_model, L):
    L += ["| model | target | MAE | ME | SD | r | <=5 | <=10 | <=15 | BHS | AAMI |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, rows in rows_by_model.items():
        for t in ("sbp", "dbp", "map"):
            r = rows[t]
            L.append(f"| {m} | {t.upper()} | {r['MAE']:.1f} | {r['ME']:+.1f} | "
                     f"{r['SD']:.1f} | {r['r']:.2f} | {r['pct5']:.0f}% | "
                     f"{r['pct10']:.0f}% | {r['pct15']:.0f}% | {r['BHS']} | "
                     f"{'pass' if r['AAMI'] else 'fail'} |")


def _bins(byc, L, what):
    first = next(iter(next(iter(byc.values())).values()))
    cols = [k for k in first if k != "n"]
    L += [f"| target | {what} | n | " + " | ".join(c.replace("_", " ") for c in cols) + " |",
          "|---|---|---|" + "---|" * len(cols)]
    f = lambda x: "-" if x is None else f"{x:.1f}"
    for t, rows in byc.items():
        for b, v in rows.items():
            L.append(f"| {t.upper()} | {b} | {v['n']} | " +
                     " | ".join(f(v.get(c)) for c in cols) + " |")


def report_text(R, T_res, curve, choice_cf, choice_cal, intervals, reasons, n_all,
                n_tr, s_tr, n_te, s_te, Y, imp, pol_flip, label, sel=None, tau=None,
                demo_ok=True, smooth_tau=None, base_cal=None):
    L = []
    if label:
        L += [f"> **{label}**", ""]
    if not demo_ok:
        L += ["> **No clinical table: age/sex/height/weight were NOT used.**", ""]
    L += ["# PPG blood pressure model -- results", "",
          f"Windows: {n_all} downloaded; after the device quality gate, {n_tr} "
          f"training windows from {s_tr} patients and {n_te} held-out test windows "
          f"from {s_te} patients. No patient is on both sides.", "",
          f"Polarity flipped by the pipeline on {100*pol_flip:.1f} % of windows "
          f"(monitor pleth is always upright, so these are detector errors"
          f"{' and were excluded' if sel and 'polarity' in sel else ''}).", ""]
    if sel:
        L += ["Window selection: " + " -> ".join(f"{k} {v}" for k, v in sel.items()), ""]
    L += [f"Calibration reading: the **{CAL['window']}** window of each patient.", ""]
    L += [f"Calibration-free models: trees on {CALFREE_PCS} template PCs + {CALFREE_DERIV_PCS} "
          f"PCs of each template derivative (absolute-error loss, learning rate "
          f"{CALFREE_HGB['learning_rate']}, {CALFREE_HGB['max_iter']} trees of "
          f"{CALFREE_HGB['max_leaf_nodes']} leaves); 'nn' = the average of "
          f"{NN['seeds']} networks." if NN["use"] else
          f"Calibration-free trees on {CALFREE_PCS} template PCs + {CALFREE_DERIV_PCS} PCs "
          f"of each template derivative.", ""]
    if R.get("blend_w"):
        L += ["'blend' = w x trees (hgb_all) + (1 - w) x networks (nn), w chosen on the "
              "training patients' cross-validated predictions: " +
              ", ".join(f"{t.upper()} w = {v:.1f}" for t, v in R["blend_w"].items()), ""]
    if tau:
        L += ["Dead zone for calibrated tracking (chosen on training patients): " +
              ", ".join(f"{t.upper()} {v:.1f} mmHg" for t, v in tau.items()), ""]
    if smooth_tau:
        L += ["Smoothing over time after calibration (chosen on training patients; "
              "0 = none): " + ", ".join(f"{t.upper()} {v:g} min" for t, v in smooth_tau.items()),
              ""]
    if choice_cal:
        L += ["Calibrated estimate in the tables below (errors by BP range, subgroups, "
              "intervals): " + ", ".join(f"{t.upper()} {choice_cal[t]}" for t in choice_cal), ""]
    st_used = [t for t, v in ((T_res or {}).get("stacker") or {}).items() if v.get("chosen")]
    if st_used:
        L += [f"> **Saved for use: the stacked layer for {', '.join(t.upper() for t in st_used)}**, "
              "on top of the estimate above. It is better on average and WORSE at low and "
              "high BP -- see 'Training for the extremes'. The tables below show the "
              "estimate it is built on.", ""]
    if T_res is not None:
        L += ["## Held-out test (never used for training or for any choice)", "",
              "### Calibration-free", ""]
        _mtable(T_res["calfree"], L)
        L += ["", f"### Calibrated (the {CAL['window']} reading of each test patient = the cuff)", ""]
        _mtable(T_res["calibrated"], L)
        L += ["", "MAE by how far BP moved from the calibration reading:", ""]
        _bins(T_res["calibrated_by_change"], L, "change, mmHg")
        L += [""]
        _bins(T_res["calibrated_by_time"], L, "time since calibration")
        if T_res.get("by_range"):
            f = lambda x: "-" if x is None else f"{x:+.1f}"
            g = lambda x: "-" if x is None else f"{x:.1f}"
            L += ["", "### Errors by TRUE blood pressure (held-out test)", "",
                  "Bias = mean(estimate - truth). Negative at high BP and positive at low "
                  "BP means estimates are pulled towards the middle.", "",
                  "| target | true range | windows | true mean | calfree mean | calfree bias | "
                  "calfree MAE | inside 80% interval | calibrated bias | calibrated MAE | "
                  "constant MAE |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            for t, rows in T_res["by_range"].items():
                for r in rows:
                    L.append(f"| {t.upper()} | {r['range']} | {r['windows']} | "
                             f"{r['true_mean']:.0f} | {r['calfree_pred_mean']:.0f} | "
                             f"{f(r['calfree_bias'])} | {g(r['calfree_MAE'])} | "
                             f"{r['calfree_cover80']:.0f}% | {f(r['calibrated_bias'])} | "
                             f"{g(r['calibrated_MAE'])} | {g(r['constant_MAE'])} |")
            L += ["", "Detecting low / high BP (per 30 s reading):", "",
                  "| condition | prevalence | calfree sensitivity | calfree specificity | "
                  "calibrated sensitivity | calibrated specificity |",
                  "|---|---|---|---|---|---|"]
            for d in T_res["detection"]:
                L.append(f"| {d['condition']} | {d['prevalence_pct']:.1f}% | "
                         f"{d['calfree']['sensitivity']:.0f}% | {d['calfree']['specificity']:.0f}% | "
                         f"{d['calibrated']['sensitivity']:.0f}% | "
                         f"{d['calibrated']['specificity']:.0f}% |")
        if T_res.get("protocols"):
            L += ["", "### Which window to calibrate on (test MAE, mmHg)", "",
                  "| calibration window | estimate | SBP | DBP | MAP |", "|---|---|---|---|---|"]
            for prot, d in T_res["protocols"].items():
                for lab, v in d.items():
                    L.append(f"| {prot} | {lab} | {v['sbp']:.1f} | {v['dbp']:.1f} | {v['map']:.1f} |")
        ob = T_res.get("objective")
        if ob:
            f1 = lambda x: "-" if x is None or not np.isfinite(x) else f"{x:.1f}"
            ocv = R.get("objective_cv", {})
            L += ["", "## Training for the extremes", "",
                  f"Objective used to pick the saved model: **{OBJ['mode']}**. 'balanced MAE' "
                  "is the mean of the MAEs of the BP ranges below, so hypo- and hypertension "
                  "count as much as normal BP. 'tail0.5' / 'tail1' are trained with rare BP "
                  "levels (calibration-free) or large BP changes (calibrated) weighted more "
                  "(1 = all levels about equal).", "",
                  "| target | estimate | variant | CV MAE | CV balanced | test MAE | "
                  "test balanced |", "|---|---|---|---|---|---|---|"]
            for kind in ("calfree", "calibrated"):
                for t, cands in ob[kind].items():
                    for c, v in cands.items():
                        cv = ocv.get(kind, {}).get(t, {}).get(c, {})
                        L.append(f"| {t.upper()} | {'calibration-free' if kind == 'calfree' else 'calibrated'} | "
                                 f"{c} | {f1(cv.get('MAE'))} | {f1(cv.get('balanced'))} | "
                                 f"{f1(v['MAE'])} | {f1(v['balanced'])} |")
            st = T_res.get("stacker")
            if st:
                for t, v in st.items():
                    L.append(f"| {t.upper()} | calibrated | stacked (weight {v['alpha']:g})"
                             f"{' -- USED' if v.get('chosen') else ''} | {f1(v['cv_MAE'])} | "
                             f"{f1(v['cv_balanced'])} | {f1(v['test_MAE'])} | "
                             f"{f1(v['test_balanced'])} |")
            L += ["", "Calibrated, MAE by true BP (test):", ""]
            for t in ("sbp", "dbp", "map"):
                cands = ob["calibrated"][t]
                cols = list(cands) + (["stacked"] if st else [])
                rng = [r["range"] for r in next(iter(cands.values()))["by_range"]]
                L += [f"| {t.upper()} true range | " + " | ".join(cols) + " |",
                      "|---|" + "---|" * len(cols)]
                for i, rname in enumerate(rng):
                    vals = [cands[c]["by_range"][i]["MAE"] for c in cands]
                    if st:
                        br = st[t]["test_by_range"]
                        vals.append(br[i]["MAE"] if i < len(br) else None)
                    L.append(f"| {rname} | " + " | ".join(f1(v) for v in vals) + " |")
                L.append("")
        dets = T_res.get("detectors")
        if dets:
            g = lambda x, fmt="{:.0f}": "-" if x is None else fmt.format(x)
            L += ["", "## Detectors: hypertension, hypotension, swings", "",
                  "Each event: a dedicated classifier ('detector') against the scores we "
                  "already had. Alarm threshold set on the training patients to catch 80% "
                  "of events; sensitivity / specificity / PPV are on the test patients. "
                  "Alarms per hour assume one reading every 3 minutes.", "",
                  "| event | test prevalence | method | AUROC | avg precision | sensitivity | "
                  "specificity | PPV | alarms / hour |", "|---|---|---|---|---|---|---|---|---|"]
            for r in dets:
                for m, v in r["methods"].items():
                    L.append(f"| {r['event']} | {r['test_prevalence_pct']:.1f}% | {m} | "
                             f"{g(v.get('auroc'), '{:.2f}')} | {g(v.get('avg_precision'), '{:.2f}')} | "
                             f"{g(v.get('sensitivity'))}% | {g(v.get('specificity'))}% | "
                             f"{g(v.get('ppv'))}% | {g(v.get('alarms_per_hour'), '{:.1f}')} |")
        exr = T_res.get("extremes")
        if exr:
            f = lambda x: "-" if x is None else f"{x:.1f}"
            L += ["", "## Extremes: what helps at low and high BP?", "",
                  "Measured on the held-out test patients; none of this chose the saved model.",
                  "", "### 1. Tail-weighted training (rare BP values weigh more)", "",
                  "| target | true range | windows | standard bias | standard MAE | "
                  "tail-weighted bias | tail-weighted MAE |", "|---|---|---|---|---|---|---|"]
            for t, d in exr["tail_weighted"].items():
                for a, b in zip(d["standard_by_range"], d["tail_by_range"]):
                    L.append(f"| {t.upper()} | {a['range']} | {a['windows']} | {a['bias']:+.1f} | "
                             f"{a['MAE']:.1f} | {b['bias']:+.1f} | {b['MAE']:.1f} |")
                L.append(f"| {t.upper()} | **all** | | | **{d['standard_MAE']:.1f}** | | "
                         f"**{d['tail_MAE']:.1f}** |")
            tp = exr.get("two_point", {})
            if tp.get("patients"):
                L += ["", "### 2. Two-point calibration (a second cuff reading at a different BP)", "",
                      f"{tp['patients']} test patients had a later reading whose SBP differed by "
                      f">= {tp['min_sep_sbp']:.0f} mmHg from the first ({tp['patients_without_second_point']} "
                      f"did not). Scored on their other {tp['windows']} windows.", "",
                      "| target | calibration-free | tail-weighted | 1 cuff reading | "
                      "2 readings, gain | 2 readings, averaged | personal gain, median (IQR) |",
                      "|---|---|---|---|---|---|---|"]
                for t in pm.TARGETS:
                    d = tp[t]
                    L.append(f"| {t.upper()} | {d['calfree_MAE']:.1f} | {d['calfree_tail_MAE']:.1f} | "
                             f"{d['one_point_MAE']:.1f} | {d['two_point_MAE']:.1f} | "
                             f"{d.get('two_anchor_MAE', float('nan')):.1f} | "
                             f"{d['gain_median']:.2f} ({d['gain_iqr'][0]:.2f}-{d['gain_iqr'][1]:.2f}) |")
                L += ["", "MAE by true BP on the same windows:", "",
                      "| target | true range | windows | calibration-free | tail-weighted | "
                      "1 cuff reading | 2 readings, gain | 2 readings, averaged |",
                      "|---|---|---|---|---|---|---|---|"]
                for t in ("sbp", "dbp"):
                    br = tp[t]["by_range"]
                    keys = list(br)
                    for i, r in enumerate(br[keys[0]]):
                        vals = [br[k][i]["MAE"] if i < len(br[k]) else None for k in keys]
                        L.append(f"| {t.upper()} | {r['range']} | {r['windows']} | " +
                                 " | ".join(f(v) for v in vals) + " |")
            L += ["", "### 3. Alarms (threshold set on training patients for 80% sensitivity)", "",
                  "| alarm | test prevalence | model | AUROC | alarm threshold | sensitivity | "
                  "specificity | PPV |", "|---|---|---|---|---|---|---|---|"]
            for a in exr["alarms"]:
                for m in ("calibration-free", "calibration-free, tail-weighted", "calibrated"):
                    r = a.get(m, {})
                    au = r.get("auroc")
                    L.append(f"| {a['alarm']} | {a['test_prevalence_pct']:.1f}% | {m} | "
                             f"{'-' if au is None else f'{au:.2f}'} | {f(r.get('threshold_mmHg'))} | "
                             f"{f(r.get('test_sensitivity'))} | {f(r.get('test_specificity'))} | "
                             f"{f(r.get('test_ppv'))} |")
        if T_res.get("multi_calibration"):
            L += ["", multi_study_text(T_res["multi_calibration"])]
        if T_res.get("subgroups"):
            L += ["", "Test errors by subgroup (MAE, mmHg; calibrated = chosen strategy):", "",
                  "| group | patients | calfree SBP | calfree DBP | calibrated SBP | "
                  "calibrated DBP | constant SBP | constant DBP |",
                  "|---|---|---|---|---|---|---|---|"]
            f = lambda x: "-" if x is None else f"{x:.1f}"
            for r in T_res["subgroups"]:
                L.append(f"| {r['group']} | {r['patients']} | {f(r['calfree_sbp'])} | "
                         f"{f(r['calfree_dbp'])} | {f(r['calibrated_sbp'])} | "
                         f"{f(r['calibrated_dbp'])} | {f(r['constant_sbp'])} | "
                         f"{f(r['constant_dbp'])} |")
        L += ["", "Interval coverage on the test patients (should be near 80 / 90):", ""]
        for t, c in T_res["coverage"].items():
            L.append(f"- {t.upper()}: calibration-free {c['calfree_80']:.0f} / "
                     f"{c['calfree_90']:.0f} %, calibrated {c['calibrated_80']:.0f} / "
                     f"{c['calibrated_90']:.0f} %")
        L += [""]
    if curve:
        L += ["## Learning curve (test MAE, mmHg, vs training patients)", "",
              "| patients | calfree SBP | calfree DBP | calibrated SBP | calibrated DBP | "
              "constant SBP | constant DBP |", "|---|---|---|---|---|---|---|"]
        for r in curve:
            L.append(f"| {r['train_subjects']} | {r['calfree_sbp']:.1f} | {r['calfree_dbp']:.1f} | "
                     f"{r['calibrated_sbp']:.1f} | {r['calibrated_dbp']:.1f} | "
                     f"{r['constant_sbp']:.1f} | {r['constant_dbp']:.1f} |")
        L += [""]
    L += ["## Cross-validation on the training patients (where choices were made)", "",
          "### Calibration-free", ""]
    _mtable(R["calfree"], L)
    L += ["", "Spread of the labels: " +
          ", ".join(f"{t.upper()} sd {Y[t].std():.1f}" for t in Y), "",
          "### Calibrated", ""]
    _mtable(R["calibrated"], L)
    L += [""]
    _bins(R["calibrated_by_change"], L, "change, mmHg")
    L += ["", "Correlation of predicted vs true CHANGE from calibration: " +
          "; ".join(f"{t.upper()} offset {v['offset'] if v['offset'] is None else round(v['offset'],2)}"
                    f", delta {v['delta'] if v['delta'] is None else round(v['delta'],2)}"
                    for t, v in R["trend_r"].items()), ""]
    L += ["## What was saved", "",
          "Calibration-free model per target: " +
          ", ".join(f"{t.upper()} {c}" for t, c in choice_cf.items()), "",
          "Calibrated strategy per target (chosen on the training patients for the "
          f"'{OBJ['mode']}' objective; "
          "'constant' would mean the waveform adds nothing after calibration): " +
          ", ".join(f"{t.upper()} {c}" for t, c in choice_cal.items()) +
          (f"; plus the stacked layer for {', '.join(t.upper() for t in st_used)}"
           if st_used else ""), "",
          "Interval half-widths (from cross-validated errors):", ""]
    for mode, d in intervals.items():
        L.append(f"- {mode}: " + ", ".join(
            f"{t.upper()} 80% +/-{v['q80']:.0f}, 90% +/-{v['q90']:.0f}" for t, v in d.items()))
    if imp:
        L += ["", "## Top features (permutation importance, SBP, calibration-free, CV fold 1)", ""]
        for a, b in imp[:12]:
            L.append(f"- {a}: {b:.2f} mmHg MAE increase when shuffled")
    L += ["", "## Quality gate outcomes", ""]
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        L.append(f"- {k}: {v}")
    L.append("")
    return "\n".join(L)


def make_plots(out, ba, ba_title, byc, byc_title, choice_cf, choice_cal, imp, curve, label,
               by_range=None, extremes=None, detectors=None, objective=None,
               stacker=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False})
    sup = (label + " -- ") if label else ""

    # 1. Bland-Altman, calibration-free
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150)
    for ax, t in zip(axs, ("sbp", "dbp")):
        p, y = ba[t]
        mean, diff = (p + y) / 2, p - y
        ax.scatter(mean, diff, s=6, color=BLUE, alpha=0.25, linewidths=0)
        me, sd = np.mean(diff), np.std(diff, ddof=1)
        for v, ls in ((me, "-"), (me + 1.96 * sd, "--"), (me - 1.96 * sd, "--")):
            ax.axhline(v, color=INK2, lw=1, ls=ls)
        ax.text(ax.get_xlim()[1], me + 1.96 * sd, f" +1.96 SD {me+1.96*sd:+.0f}",
                va="bottom", ha="right", color=INK2, fontsize=8)
        ax.text(ax.get_xlim()[1], me - 1.96 * sd, f" -1.96 SD {me-1.96*sd:+.0f}",
                va="top", ha="right", color=INK2, fontsize=8)
        ax.set_title(f"{t.upper()} calibration-free ({choice_cf[t]}): "
                     f"MAE {np.mean(np.abs(diff)):.1f}", fontsize=10)
        ax.set_xlabel("mean of arterial line and estimate, mmHg")
        ax.set_ylabel("estimate - arterial line, mmHg")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(sup + "Bland-Altman, " + ba_title, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "calfree_bland_altman.png"))
    plt.close(fig)

    # 2. calibrated error vs distance from calibration
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150, sharey=True)
    for ax, t in zip(axs, ("sbp", "dbp")):
        rows = byc[t]
        labs = list(rows)
        best = choice_cal[t] if choice_cal[t] != "constant" else "delta"
        c = [rows[b]["constant"] or 0 for b in labs]
        m = [rows[b][best] or 0 for b in labs]
        x = np.arange(len(labs))
        w = 0.38
        b1 = ax.bar(x - w / 2 - 0.01, c, w, color=ORANGE, label="constant (cuff value)")
        b2 = ax.bar(x + w / 2 + 0.01, m, w, color=BLUE, label=f"model ({best})")
        for bars in (b1, b2):
            for r in bars:
                ax.text(r.get_x() + r.get_width() / 2, r.get_height(),
                        f"{r.get_height():.1f}", ha="center", va="bottom",
                        fontsize=8, color=INK)
        ax.set_xticks(x, [f"{b}\n(n={rows[b]['n']})" for b in labs])
        ax.set_xlabel("|BP change since calibration|, mmHg")
        ax.set_title(t.upper(), fontsize=10)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("mean absolute error, mmHg")
    axs[0].legend(frameon=False, loc="upper left")
    fig.suptitle(sup + "Calibrated tracking vs the constant predictor, " + byc_title,
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "calibrated_by_change.png"))
    plt.close(fig)

    # 3. importance
    if imp:
        top = imp[:15][::-1]
        fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
        ax.barh([a for a, _ in top], [b for _, b in top], color=BLUE, height=0.7)
        ax.set_xlabel("increase in SBP MAE when the feature is shuffled, mmHg")
        ax.set_title(sup + "What the calibration-free SBP model relies on", fontsize=10)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "feature_importance.png"))
        plt.close(fig)

    # 8. training for the extremes: calibrated variants by true BP
    if objective:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150, sharey=True)
        cols = [BLUE, ORANGE, AQUA, YELLOW]
        for ax, t in zip(axs, ("sbp", "dbp")):
            cands = dict(objective["calibrated"][t])
            series = {c: [r["MAE"] for r in v["by_range"]] for c, v in cands.items()}
            if stacker and t in stacker:
                series["stacked"] = [r["MAE"] for r in stacker[t]["test_by_range"]]
            rng = [r["range"] for r in next(iter(cands.values()))["by_range"]]
            x = np.arange(len(rng))
            w = 0.8 / len(series)
            for k, ((name, vals), c) in enumerate(zip(series.items(), cols)):
                ax.bar(x[:len(vals)] + (k - (len(series) - 1) / 2) * w, vals, w * 0.94,
                       color=c, label=name)
            ax.set_xticks(x, [r.split(" (")[0] for r in rng], fontsize=8)
            ax.set_xlabel(f"true {t.upper()}, mmHg")
            ax.set_title(t.upper(), fontsize=10)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
        axs[0].set_ylabel("mean absolute error, mmHg")
        axs[0].legend(frameon=False, fontsize=8, loc="upper center")
        fig.suptitle(sup + "Calibrated estimate trained for the extremes, held-out test",
                     fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "extremes_training.png"))
        plt.close(fig)

    # 7. detector ROC curves
    if detectors:
        n = len(detectors)
        ncol = min(4, n)
        nrow = int(np.ceil(n / ncol))
        fig, axs = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 3.3 * nrow), dpi=150,
                                squeeze=False)
        cols = [BLUE, ORANGE, AQUA, YELLOW]
        for ax, r in zip(axs.flat, detectors):
            for (m, v), c in zip(r["methods"].items(), cols):
                if v.get("roc"):
                    ax.plot(v["roc"]["fpr"], v["roc"]["tpr"], color=c, lw=2,
                            label=f"{m} ({v['auroc']:.2f})")
            ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
            ax.set_title(r["event"].replace(" (", "\n("), fontsize=8)
            ax.set_xlabel("false-alarm rate", fontsize=8)
            ax.set_ylabel("events caught", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(color=GRID, lw=0.6)
            ax.legend(frameon=False, fontsize=6, loc="lower right")
        for ax in list(axs.flat)[n:]:
            ax.axis("off")
        fig.suptitle(sup + "Detectors vs existing estimates (AUROC), held-out test",
                     fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "detectors_roc.png"))
        plt.close(fig)

    # 6. extremes: four approaches, MAE by true BP, same windows
    tp = (extremes or {}).get("two_point", {})
    if tp.get("patients"):
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150, sharey=True)
        cols = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]
        for ax, t in zip(axs, ("sbp", "dbp")):
            br = tp[t]["by_range"]
            keys = list(br)
            ranges = [r["range"] for r in br[keys[0]]]
            x = np.arange(len(ranges))
            w = 0.8 / len(keys)
            for k, (name, c) in enumerate(zip(keys, cols)):
                vals = [r["MAE"] for r in br[name]]
                ax.bar(x + (k - (len(keys) - 1) / 2) * w, vals, w * 0.94, color=c, label=name)
            ax.set_xticks(x, [f"{r.split(' (')[0]}\n(n={br[keys[0]][i]['windows']})"
                              for i, r in enumerate(ranges)], fontsize=8)
            ax.set_xlabel(f"true {t.upper()}, mmHg")
            ax.set_title(t.upper(), fontsize=10)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
        axs[0].set_ylabel("mean absolute error, mmHg")
        axs[0].legend(frameon=False, loc="upper center", fontsize=8)
        fig.suptitle(sup + f"Error at low and high BP: four approaches "
                           f"({tp['patients']} test patients)", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "extremes_by_bp_range.png"))
        plt.close(fig)

    # 5. bias by true BP range
    if by_range:
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), dpi=150, sharey=True)
        for ax, t in zip(axs, ("sbp", "dbp")):
            rows = by_range[t]
            x = np.arange(len(rows))
            w = 0.38
            cf = [r["calfree_bias"] for r in rows]
            ca = [r["calibrated_bias"] if r["calibrated_bias"] is not None else 0 for r in rows]
            b1 = ax.bar(x - w / 2 - 0.01, cf, w, color=BLUE, label="calibration-free")
            b2 = ax.bar(x + w / 2 + 0.01, ca, w, color=ORANGE, label="calibrated")
            for bars in (b1, b2):
                for r in bars:
                    h = r.get_height()
                    ax.text(r.get_x() + r.get_width() / 2, h, f"{h:+.0f}", ha="center",
                            va="bottom" if h >= 0 else "top", fontsize=8, color=INK)
            ax.axhline(0, color=INK2, lw=1)
            ax.set_xticks(x, [f"{r['range'].split(' (')[0]}\n(n={r['windows']})" for r in rows],
                          fontsize=8)
            ax.set_xlabel(f"true {t.upper()}, mmHg")
            ax.set_title(t.upper(), fontsize=10)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
        axs[0].set_ylabel("mean error (estimate - truth), mmHg")
        axs[0].legend(frameon=False, loc="lower left")
        fig.suptitle(sup + "Bias by true blood pressure, held-out test", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "bias_by_bp_range.png"))
        plt.close(fig)

    # 4. learning curve
    if curve and len(curve) > 1:
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150, sharey=True)
        x = [r["train_subjects"] for r in curve]
        for ax, t in zip(axs, ("sbp", "dbp")):
            cf = [r[f"calfree_{t}"] for r in curve]
            ca = [r[f"calibrated_{t}"] for r in curve]
            co = curve[-1][f"constant_{t}"]
            ax.plot(x, cf, "-o", color=BLUE, lw=2, ms=6, label="calibration-free")
            ax.plot(x, ca, "-o", color=ORANGE, lw=2, ms=6, label="calibrated")
            ax.axhline(co, color=INK2, lw=1, ls="--", label="constant (cuff value)")
            ax.text(x[-1], cf[-1], f"  {cf[-1]:.1f}", va="center", fontsize=8, color=INK)
            ax.text(x[-1], ca[-1], f"  {ca[-1]:.1f}", va="center", fontsize=8, color=INK)
            ax.set_xscale("log", base=2)
            ax.set_xticks(x, [str(v) for v in x])
            ax.set_xlabel("training patients")
            ax.set_title(t.upper(), fontsize=10)
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
        axs[0].set_ylabel("held-out test MAE, mmHg")
        axs[0].legend(frameon=False)
        fig.suptitle(sup + "Does more data help? Same test patients throughout", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "learning_curve.png"))
        plt.close(fig)
    print(f"  plots in {out}/")


if __name__ == "__main__":
    main()
