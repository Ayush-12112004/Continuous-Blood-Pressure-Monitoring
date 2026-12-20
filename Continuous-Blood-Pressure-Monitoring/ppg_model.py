#!/usr/bin/env python3
"""
ppg_model.py -- the part of the BP model that has to run everywhere:
on the public training data, on your captures, and eventually on the phone.

Needs only numpy + scipy (no scikit-learn). The trained model is a plain
JSON file -- tree tables and coefficients -- so the phone can download it and
evaluate it with the ~30 lines in TreeTable.predict, in any language.

Two rules this file exists to enforce:

  1. ONE signal path. Every window, whether it came from VitalDB's monitor
     at 500 Hz or from your MAX30102 at 400 Hz, goes through the same
     resampling (-> 100 Hz -> 400 Hz) and the same ppg_calib.signal_features
     before the model sees it. A model trained on numbers computed one way
     and fed numbers computed another way is silently wrong.

  2. ONLY shape and timing. Pulse amplitude and DC level are not comparable
     between a hospital monitor (auto-scaled) and a raw reflectance sensor,
     so nothing amplitude-dependent is a model input.
"""

import json
import math
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

import ppg_calib as pc

FORMAT = "ppg-bp-model/2"
# /2 (ppg_train 2.8+): hypertension / diabetes inputs and a tracker that takes
# the cuff values. Older copies of this file read only /1, so they refuse a
# /2 model cleanly instead of feeding it the wrong inputs; this file reads both.
FORMATS_READ = ("ppg-bp-model/1", "ppg-bp-model/2")
# Bump whenever ppg_calib / ppg_model feature code changes: feature files made
# on another machine with a different version must not be mixed.
FEATURE_VERSION = "f2"
# How YOUR captures are turned into readings: the route to 100 Hz (see
# to_analysis_rate) and which part of a capture is used (ppg_calib drops only
# the unsettled start). VitalDB's features do not depend on either, so this
# is versioned separately; personal calibration files record it.
SIGNAL_PATH = "p4-fixed-10s-start-20s-readings"
MODEL_FS = 400.0          # rate the feature extractor runs at
STORE_FS = 100.0          # common intermediate rate (public data stored here)
WIN_S = 20.0              # one device reading: the clip records a 30 s window and
                          # keeps the last 20 s. (Training windows are set apart:
                          # vitaldb_fetch.py --win, 30 s for the current model.)
START_DISCARD_S = 10.0    # the first 10 s of every recording are not used
N_TEMPLATE = 128         # beat shape samples: PCA inputs for trees, raw input for the net
N_PCS = 8

# Amplitude-invariant features from ppg_calib.extract / signal_features.
SHAPE_FEATURES = [
    "hr_bpm", "sdnn_ms", "rmssd_ms",
    "upstroke_ms", "decay_ms", "rise_decay_ratio",
    "width_25_ms", "width_50_ms", "width_75_ms", "crest_time_ratio",
    "t_notch_ms", "notch_height_ratio", "ipa_ratio",
    "has_dia_peak", "t_dia_peak_ms", "reflection_index", "augmentation_index",
    "ba_ratio", "ca_ratio", "da_ratio", "ea_ratio", "ageing_index",
    "t_apg_b_ms", "t_apg_c_ms", "t_apg_d_ms", "t_apg_e_ms",
    "apg_a_norm",          # a-wave / pulse amplitude: curvature, scale-free
    "stiffness_index",     # height / (t_dia - t_sys), when a diastolic peak exists
]
DEMO_FEATURES = ["age", "sex_male", "height_cm", "weight_kg", "bmi", "htn", "dm"]
# Models trained before ppg_train 2.8 used only the first five. Each model file
# lists its own ('inputs' -> 'demographics'), and BPModel builds the vector
# from that list, so older model files keep working.
DEMO_FEATURES_V1 = DEMO_FEATURES[:5]
TARGETS = ["sbp", "dbp", "map"]

# Plain-language reasons for a rejected reading: what the app would show.
REJECT_TEXT = {
    "no_beats": "No pulse found -- check the sensor is on the finger pad.",
    "consistency": "Beats are inconsistent -- keep the hand still and relaxed.",
    "beats_kept": "Too few clean beats -- movement or poor contact.",
    "harmonics": "Pulse shape too weak or noisy -- warm the hand, press "
                 "gently, shield from light.",
    "artifact": "Motion artefact -- keep still for the whole reading.",
    "clipped": "Sensor saturated -- LED too bright or ambient light leaking.",
    "drift": "Signal still settling -- wait for the contact to stabilise.",
}


# ============================================================ signal path
def resample(x, fs_in, fs_out):
    if abs(fs_in - fs_out) < 1e-9:
        return np.asarray(x, float)
    fr = Fraction(fs_out / fs_in).limit_denominator(1000)
    return resample_poly(np.asarray(x, float), fr.numerator, fr.denominator,
                         padtype="line")


def to_analysis_rate(x, fs):
    """Any rate -> 100 Hz -> 400 Hz. Both data sources take this exact path,
    so any smoothing it does is identical for training and for use.

    A rate close to a whole multiple of 100 Hz (the MAX30102's ~398 Hz) is
    first decimated by that whole number with resample_poly(x, 1, k) --
    exactly what the Bluetooth clip does on the board before sending. A
    capture recorded by wire and a reading sent by the clip then take the
    identical path; going straight from 397.7 Hz to 100 Hz instead changes the
    second-derivative features by several per cent (the 40-50 Hz band, sensor
    noise, is filtered differently). Data already at 100 Hz -- the VitalDB
    training windows -- is unaffected."""
    x = np.asarray(x, float)
    k = int(round(fs / STORE_FS))
    if k >= 2 and abs(fs / k - STORE_FS) <= 0.03 * STORE_FS:
        x = resample_poly(x, 1, k, padtype="line")
        fs = fs / k
    return resample(resample(x, fs, STORE_FS), STORE_FS, MODEL_FS)


def stiffness_index(feats, height_cm):
    """Height / (diastolic - systolic peak time), when a diastolic peak exists.
    The one input that depends on the profile: the phone app recomputes it
    for stored readings when the height changes."""
    dt = (feats.get("t_dia_peak_ms", np.nan) - feats.get("t_sys_peak_ms", np.nan)) / 1000
    h = np.nan if height_cm is None else float(height_cm)
    return (h / 100.0) / dt if (np.isfinite(dt) and dt > 0.02 and np.isfinite(h)) else np.nan


def min_beats_for(duration_s):
    """Clean beats a window needs: 20 in 30 s (the rule the model was trained
    with), in proportion for other lengths -- 13 in a 20 s reading."""
    return max(8, int(round(20.0 * duration_s / 30.0)))


def analyse_window(sig, fs, clipped=0, drift_pct_per_min=float("nan"),
                   height_cm=float("nan")):
    """One device reading -> features, template and the quality verdict.

    Returns a dict with ok (bool), reason (key into REJECT_TEXT or None),
    feats (dict), quality (dict), template (array or None)."""
    x = to_analysis_rate(sig, fs)
    try:
        feats, q, res = pc.signal_features(x, MODEL_FS)
    except pc.CaptureError:
        return {"ok": False, "reason": "no_beats", "feats": {}, "quality": {},
                "template": None}
    tpl = pc.beat_template(res["avg"], res["n_pre"], MODEL_FS, res["rr"], N_TEMPLATE)

    f = dict(feats)
    f.update({k: q[k] for k in ("hr_bpm", "sdnn_ms", "rmssd_ms")})
    amp = feats.get("pulse_amplitude", np.nan)
    f["apg_a_norm"] = feats["apg_a"] / amp if amp and np.isfinite(amp) else np.nan
    f["stiffness_index"] = stiffness_index(feats, height_cm)

    min_beats = min_beats_for(len(sig) / fs)
    ok = pc.quality_gate(q["consistency"], q["beats_kept"], q["harmonics"],
                         q["artifact_pct"], clipped, drift_pct_per_min, min_beats)
    reason = None
    if not ok:
        if clipped:
            reason = "clipped"
        elif np.isfinite(drift_pct_per_min) and abs(drift_pct_per_min) >= 8:
            reason = "drift"
        elif q["artifact_pct"] >= 20:
            reason = "artifact"
        elif q["consistency"] < 0.90:
            reason = "consistency"
        elif q["beats_kept"] < min_beats:
            reason = "beats_kept"
        else:
            reason = "harmonics"
    if tpl is None:
        ok, reason = False, "no_beats"
    return {"ok": ok, "reason": reason, "feats": f, "quality": q, "template": tpl}


def shape_vector(feats):
    return np.array([float(feats.get(k, np.nan)) for k in SHAPE_FEATURES], float)


def _yes_no(v):
    """1 / 0 / nan from yes-no answers (True, 'yes', 1, 'no', ...)."""
    if v is None:
        return np.nan
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("1", "y", "yes", "true"):
            return 1.0
        if s in ("0", "n", "no", "false"):
            return 0.0
        return np.nan
    try:
        f = float(v)
    except (TypeError, ValueError):
        return np.nan
    return f if f in (0.0, 1.0) else np.nan


def demo_vector(demo, names=None):
    """demo: dict with age, sex ('M'/'F' or sex_male), height_cm, weight_kg,
    and optionally htn / dm (diagnosed high blood pressure / diabetes: yes,
    no, or unknown; also accepted as 'hypertension' / 'diabetes').
    names: which inputs, in which order (default DEMO_FEATURES; BPModel
    passes its model file's own list)."""
    d = dict(demo or {})
    if "sex_male" not in d and "sex" in d:
        s = str(d["sex"]).upper()
        d["sex_male"] = 1.0 if s.startswith("M") else (0.0 if s.startswith("F") else np.nan)
    if "bmi" not in d and d.get("height_cm") and d.get("weight_kg"):
        d["bmi"] = float(d["weight_kg"]) / (float(d["height_cm"]) / 100.0) ** 2
    for k, alt in (("htn", "hypertension"), ("dm", "diabetes")):
        d[k] = _yes_no(d.get(k, d.get(alt)))
    return np.array([float(d.get(k, np.nan)) if d.get(k) is not None else np.nan
                     for k in (names or DEMO_FEATURES)], float)


def cuff_vector(bp):
    """[sbp, dbp, map] of a cuff reading; MAP from SBP and DBP if missing."""
    bp = bp or {}
    f = lambda k: float(bp[k]) if bp.get(k) is not None else np.nan
    sbp, dbp, mp = f("sbp"), f("dbp"), f("map")
    if not np.isfinite(mp) and np.isfinite(sbp) and np.isfinite(dbp):
        mp = dbp + (sbp - dbp) / 3.0
    return np.array([sbp, dbp, mp], float)


# ============================================================ portable models
class TreeTable:
    """A gradient-boosted tree ensemble stored as flat tables.

    Node arrays per tree: feature (-1 = leaf), threshold, missing_left,
    left, right, value. Prediction = baseline + sum of leaf values. Missing
    inputs (NaN) follow missing_left, exactly as scikit-learn does."""

    def __init__(self, d):
        self.baseline = float(d["baseline"])
        self.trees = [{k: np.asarray(v) for k, v in t.items()} for t in d["trees"]]

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        n = len(X)
        out = np.full(n, self.baseline)
        rows = np.arange(n)
        for t in self.trees:
            feat, thr, ml = t["feature"], t["threshold"], t["missing_left"]
            L, R, val = t["left"], t["right"], t["value"]
            node = np.zeros(n, np.int64)
            for _ in range(64):
                f = feat[node]
                live = f >= 0
                if not live.any():
                    break
                x = X[rows, np.where(live, f, 0)]
                go_left = np.where(np.isnan(x), ml[node] == 1, x <= thr[node])
                node = np.where(live, np.where(go_left, L[node], R[node]), node)
            out += val[node]
        return out


class Linear:
    """Median-impute -> standardise -> linear. Also fully portable."""

    def __init__(self, d):
        self.impute = np.asarray(d["impute"], float)
        self.mean = np.asarray(d["mean"], float)
        self.scale = np.asarray(d["scale"], float)
        self.coef = np.asarray(d["coef"], float)
        self.intercept = float(d["intercept"])

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, float)).copy()
        bad = ~np.isfinite(X)
        X[bad] = np.take(self.impute, np.nonzero(bad)[1])
        return ((X - self.mean) / self.scale) @ self.coef + self.intercept


def load_estimator(d):
    return TreeTable(d) if d["kind"] == "trees" else Linear(d)


def nn_raw_inputs(shape, template, demo):
    """Inputs of the neural network, before imputation and scaling: the beat
    shape (128 points), its first and second derivative (the network gets
    the APG directly), the device features and the demographics. Accepts one
    window (1-D arrays) or many (2-D)."""
    T = np.atleast_2d(np.asarray(template, float))
    n = T.shape[1]
    d1 = np.gradient(T, axis=1) * n
    d2 = np.gradient(d1, axis=1) * n
    return np.c_[T, d1, d2, np.atleast_2d(shape), np.atleast_2d(demo)]


def template_derivatives(T):
    """1st and 2nd derivative of the beat template(s), as the network and the
    calibration-free trees see them (per unit of template length)."""
    T = np.atleast_2d(np.asarray(T, float))
    n = T.shape[1]
    d1 = np.gradient(T, axis=1) * n
    return d1, np.gradient(d1, axis=1) * n


def calfree_tree_inputs(S, T, D, cpca):
    """Inputs of the calibration-free trees (model format 2): device features,
    PCs of the beat template, PCs of its 1st and 2nd derivative, and the
    demographics. cpca: {"template"|"d1"|"d2": {"mean", "components"}} from
    the model file (fitted on the training patients). One window or many."""
    T = np.atleast_2d(np.asarray(T, float))
    d1, d2 = template_derivatives(T)
    parts = [np.atleast_2d(np.asarray(S, float))]
    for key, X in (("template", T), ("d1", d1), ("d2", d2)):
        p = cpca.get(key)
        if p:
            parts.append((X - np.asarray(p["mean"], float)) @ np.asarray(p["components"], float).T)
    parts.append(np.atleast_2d(np.asarray(D, float)))
    return np.column_stack(parts)


def calfree_tree_names(cpca, demo_names=None):
    names = list(SHAPE_FEATURES)
    for key, lab in (("template", "tpl_pc"), ("d1", "d1_pc"), ("d2", "d2_pc")):
        p = cpca.get(key)
        if p:
            names += [f"{lab}{i + 1}" for i in range(len(p["components"]))]
    return names + list(demo_names or DEMO_FEATURES)


class MLP:
    """A small fully connected network stored as plain arrays: impute
    missing inputs, add missing-value indicators, clip to the training
    range, standardise, then ReLU layers and a linear output. Outputs are
    SBP, DBP and MAP together."""

    def __init__(self, d):
        a = lambda k: np.asarray(d[k], float)
        self.impute, self.lo, self.hi = a("impute"), a("raw_min"), a("raw_max")
        self.ind_cols = np.asarray(d["ind_cols"], int)
        self.mean, self.scale = a("mean"), a("scale")
        self.W = [np.asarray(w, float) for w in d["W"]]
        self.b = [np.asarray(b, float) for b in d["b"]]
        self.y_mean, self.y_scale = a("y_mean"), a("y_scale")
        self.outputs = list(d["outputs"])

    def transform(self, R):
        R = np.atleast_2d(np.asarray(R, float)).copy()
        miss = ~np.isfinite(R)
        ind = miss[:, self.ind_cols].astype(float)
        R[miss] = np.take(self.impute, np.nonzero(miss)[1])
        R = np.clip(R, self.lo, self.hi)
        return (np.c_[R, ind] - self.mean) / self.scale

    def predict(self, R):
        h = self.transform(R)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0.0)
        return h * self.y_scale + self.y_mean


def nn_members(m):
    """The networks of a model file: 'nn' (the first; all that older files
    hold) plus 'nn_more' (the rest of the ensemble)."""
    if m.get("nn_members"):                     # test files of 2026-12-16
        return list(m["nn_members"])
    return ([m["nn"]] if m.get("nn") else []) + list(m.get("nn_more") or [])


class MLPEnsemble:
    """Several networks trained with different random starts; the estimate
    is their average (steadier than any one of them). Same interface as MLP."""

    def __init__(self, members):
        self.members = [m if isinstance(m, MLP) else MLP(m) for m in members]
        self.outputs = self.members[0].outputs

    def predict(self, R):
        return np.mean([m.predict(R) for m in self.members], axis=0)


class BPModel:
    """Loads ppg_bp_model.json and turns analysed windows into BP estimates
    with an interval. Two modes:

      calibration-free  population model; only as good as the population
                        resembles you -- expect large errors
      calibrated        anchored to one cuff reading of YOUR OWN: predicts
                        the CHANGE since that reading and adds it on
    """

    def __init__(self, path_or_dict):
        if isinstance(path_or_dict, dict):
            m = path_or_dict
        else:
            with open(path_or_dict) as fh:
                m = json.load(fh)
        if m.get("format") not in FORMATS_READ:
            raise ValueError(f"not a model file this app can read ({m.get('format')}); "
                             f"update ppg_model.py")
        self.m = m
        self.pca_mean = np.asarray(m["template_pca"]["mean"], float)
        self.pca_comp = np.asarray(m["template_pca"]["components"], float)
        # Several networks (model format 2) are averaged; older files hold one.
        members = nn_members(m)
        self.nn = MLPEnsemble(members) if members else None
        # 'calfree_v2' (trees on template + derivative PCs, network ensemble,
        # trees + network blend) is read when present; 'calfree' is the
        # fallback that older copies of this file understand.
        cf = m.get("calfree_v2") or m["calfree"]
        self.cpca = m.get("calfree_pca") if m.get("calfree_v2") else None
        self.calfree_kind = {t: cf[t].get("kind") for t in TARGETS}
        self.calfree = {t: (None if cf[t].get("kind") in ("nn", "blend")
                            else load_estimator(cf[t])) for t in TARGETS}
        self.blend = {t: (float(cf[t]["w_trees"]), load_estimator(cf[t]["trees"]))
                      for t in TARGETS if cf[t].get("kind") == "blend"}
        self.delta = ({t: load_estimator(m["delta"][t]) for t in TARGETS}
                      if m.get("delta") else None)
        self.detectors = {k: (d, TreeTable(d["model"]))
                          for k, d in (m.get("detectors") or {}).items()}
        # the demographic / history inputs this file was trained with
        self.demo_names = list((m.get("inputs") or {}).get("demographics") or DEMO_FEATURES_V1)
        # tracker (delta) settings: since ppg_train 2.8 it can also take the
        # cuff values of the calibration reading as inputs
        self.delta_cal_bp = bool((m.get("delta_settings") or {}).get("with_cal_bp"))

    def demo_vec(self, demo):
        return demo_vector(demo, self.demo_names)

    def demo_matrix(self, D, names=None):
        """Columns of a demographics matrix built with `names` (default
        DEMO_FEATURES), reordered to this model's own inputs."""
        names = list(names or DEMO_FEATURES)
        D = np.atleast_2d(np.asarray(D, float))
        cols = [D[:, names.index(k)] if k in names else np.full(len(D), np.nan)
                for k in self.demo_names]
        return np.column_stack(cols) if cols else np.zeros((len(D), 0))

    # -- inputs
    def pcs(self, template):
        if template is None:
            return np.full(len(self.pca_comp), np.nan)
        return (np.asarray(template, float) - self.pca_mean) @ self.pca_comp.T

    def state(self, w, clip=True):
        """Window -> [shape features, template PCs] (no demographics).

        Clipped to the range seen in training: a linear model would
        otherwise extrapolate an unfamiliar waveform into absurd numbers
        (trees are flat beyond their last split, so they are unaffected).
        Readings that needed clipping are what unfamiliar() reports."""
        s = np.r_[shape_vector(w["feats"]), self.pcs(w["template"])]
        sup = self.m.get("support", {})
        if clip and "min" in sup:
            lo, hi = np.asarray(sup["min"], float), np.asarray(sup["max"], float)
            s = np.where(np.isfinite(s), np.clip(s, lo, hi), s)
        return s

    def state_batch(self, S, T, clip=True):
        """state() for many windows at once: S (n, shape features), T (n, 128)."""
        P = (np.asarray(T, float) - self.pca_mean) @ self.pca_comp.T
        s = np.c_[np.asarray(S, float), P]
        sup = self.m.get("support", {})
        if clip and "min" in sup:
            lo, hi = np.asarray(sup["min"], float), np.asarray(sup["max"], float)
            s = np.where(np.isfinite(s), np.clip(s, lo, hi), s)
        return s

    def change_how(self, t):
        """How a change since a calibration reading is predicted for target t.
        The stacked layer is a single-reading correction; with several
        readings its base strategy is used."""
        how = self.m.get("calibrated_strategy", {}).get(t, "offset")
        if how == "stacked":
            how = (self.m.get("stacker") or {}).get(t, {}).get("base", "delta")
        if how in ("delta", "delta_dz", "mix") and self.delta is None:
            how = "offset"
        return how

    def tracker_X(self, s_now, s_cal, D, y_cal=None):
        """Inputs of the tracker (delta) model: [state now - state at the
        cuff reading, state now, demographics] and, for files trained with
        it, the cuff values [SBP, DBP, MAP] at that reading."""
        s_now = np.atleast_2d(s_now)
        s_cal = np.broadcast_to(np.atleast_2d(s_cal), s_now.shape)
        X = np.c_[s_now - s_cal, s_now, np.broadcast_to(np.atleast_2d(D), (len(s_now),
                                                                         np.atleast_2d(D).shape[1]))]
        if self.delta_cal_bp:
            C = (np.full((1, 3), np.nan) if y_cal is None
                 else np.atleast_2d(np.asarray(y_cal, float)))
            X = np.c_[X, np.broadcast_to(C, (len(s_now), 3))]
        return X

    def change_batch(self, s_now, s_cal, D, t, cf_now=None, cf_cal=None, y_cal=None):
        """Predicted change from calibration window(s) to window(s), batched.
        s_now / s_cal: states from state_batch (rows paired, or s_cal one row).
        cf_now / cf_cal: calibration-free values, needed for 'offset' and 'mix'.
        y_cal: cuff values [SBP, DBP, MAP] at the calibration reading(s) (one
        row, or one per row), needed by trackers trained with them."""
        how = self.change_how(t)
        s_now = np.atleast_2d(s_now)
        if how in ("delta", "delta_dz", "mix"):
            d = self.delta[t].predict(self.tracker_X(s_now, s_cal, D, y_cal))
            if how == "delta_dz":
                tau = float(self.m.get("deadzone", {}).get(t, 0.0))
                d = np.sign(d) * np.maximum(np.abs(d) - tau, 0.0)
            if how == "mix":      # average of the tracker and the offset method
                d = 0.5 * (d + np.asarray(cf_now, float) - np.asarray(cf_cal, float))
            return d
        if how == "constant":
            return np.zeros(len(s_now))
        return np.asarray(cf_now, float) - np.asarray(cf_cal, float)

    def calfree_tree_X(self, S, T, D):
        """Inputs of the calibration-free trees / linear model: format 2 uses
        more template PCs and derivative PCs; older files the clipped state."""
        if self.cpca:
            X = calfree_tree_inputs(S, T, D, self.cpca)
            sup = self.m.get("calfree_support")
            if sup:      # as state(): a linear model must not extrapolate wildly
                lo, hi = np.asarray(sup["min"], float), np.asarray(sup["max"], float)
                X = np.where(np.isfinite(X), np.clip(X, lo, hi), X)
            return X
        return np.c_[self.state_batch(S, T), D]

    def calfree_batch(self, S, T, D, t):
        """Calibration-free estimates for many windows: S (n, shape
        features), T (n, 128), D (n, demographics)."""
        S = np.atleast_2d(np.asarray(S, float))
        T = np.atleast_2d(np.asarray(T, float))
        D = np.atleast_2d(np.asarray(D, float))
        kind = self.calfree_kind[t]
        if kind in ("nn", "blend"):
            p_nn = self.nn.predict(nn_raw_inputs(S, T, D))[:, self.nn.outputs.index(t)]
            if kind == "nn":
                return p_nn
            w, trees = self.blend[t]
            return w * trees.predict(self.calfree_tree_X(S, T, D)) + (1.0 - w) * p_nn
        return self.calfree[t].predict(self.calfree_tree_X(S, T, D))

    def calfree_inputs(self, w, demo):
        return np.r_[self.state(w), self.demo_vec(demo)]

    def delta_inputs(self, w, cal_w, demo):
        """[state now - state then, state now, demographics]: the inputs of
        the 'change' detectors (the tracker itself: tracker_X)."""
        s, s0 = self.state(w), self.state(cal_w)
        return np.r_[s - s0, s, self.demo_vec(demo)]

    def unfamiliar(self, w):
        """Waveform inputs outside the central 98 % of the training data.
        Several at once means this reading looks like nothing the model was
        trained on, and its number should be shown as low confidence."""
        sup = self.m.get("support")
        if not sup:
            return []
        s = self.state(w, clip=False)
        lo, hi = np.asarray(sup["p01"], float), np.asarray(sup["p99"], float)
        bad = np.isfinite(s) & ((s < lo) | (s > hi))
        return [n for n, b in zip(sup["names"], bad) if b]

    # -- predictions
    def calfree_value(self, w, demo, t):
        """One calibration-free estimate, from whichever model was chosen
        (the same arithmetic as calfree_batch, one window)."""
        tpl = w["template"] if w["template"] is not None else np.full(len(self.pca_mean), np.nan)
        return float(self.calfree_batch(shape_vector(w["feats"])[None, :],
                                        np.asarray(tpl, float)[None, :],
                                        self.demo_vec(demo)[None, :], t)[0])

    def predict_calfree(self, w, demo):
        out = {}
        for t in TARGETS:
            p = self.calfree_value(w, demo, t)
            q = self.m["intervals"]["calfree"][t]
            out[t] = (p, q["q80"], q["q90"])
        return out

    def predict_calibrated(self, w, demo, cal_w, cal_bp):
        """cal_bp: dict sbp/dbp/map from the cuff at the calibration reading."""
        strat = self.m.get("calibrated_strategy", {})
        out = {}
        for t in TARGETS:
            y0 = cal_bp.get(t)
            if y0 is None or not np.isfinite(y0):
                out[t] = (np.nan, np.nan, np.nan)
                continue
            how = strat.get(t, "offset")
            if how == "stacked" and t in (self.m.get("stacker") or {}):
                val = self._stacked(w, demo, cal_w, cal_bp, t)
            else:
                val = y0 + self._change(w, demo, cal_w, t, how, cal_bp)
            q = self.m["intervals"]["calibrated"][t]
            out[t] = (val, q["q80"], q["q90"])
        return out

    def multi_context(self, anchors, demo):
        """Everything about a set of calibration readings that does not
        depend on the reading being estimated: computed once, reused for
        every reading (with 10+ readings this is most of the work)."""
        dvec = self.demo_vec(demo)
        s_all = np.array([self.state(a["w"]) for a in anchors])
        c_all = np.array([cuff_vector(a["bp"]) for a in anchors])
        ctx = {"s": s_all, "demo": dvec, "n": len(anchors), "t": {}, "cuff": c_all}
        for t in TARGETS:
            use = [j for j, a in enumerate(anchors)
                   if a["bp"].get(t) is not None and np.isfinite(a["bp"].get(t))]
            how = self.change_how(t)
            y_a = np.array([anchors[j]["bp"][t] for j in use], float)
            cf_a = (np.array([self.calfree_value(anchors[j]["w"], demo, t) for j in use])
                    if how in ("offset", "mix") else None)
            k = len(use)
            d_aa = np.full((k, k), np.nan)
            jl = [(j, l) for j in range(k) for l in range(k) if j != l]
            if jl:
                J = np.array([use[j] for j, _ in jl])
                Lr = np.array([use[l] for _, l in jl])
                d = self.change_batch(s_all[Lr], s_all[J], np.repeat(dvec[None, :], len(jl), 0), t,
                                      None if cf_a is None else cf_a[[l for _, l in jl]],
                                      None if cf_a is None else cf_a[[j for j, _ in jl]],
                                      c_all[J])
                for (j, l), v in zip(jl, d):
                    d_aa[j, l] = v
            sxz, sxx = pair_sums(y_a, d_aa)
            ctx["t"][t] = {"use": use, "y_a": y_a, "how": how, "cf_a": cf_a,
                           "d_aa": d_aa, "sxz": sxz, "sxx": sxx}
        return ctx

    def predict_multi(self, w, demo, anchors, t_now=None, ctx=None):
        """Calibrated estimate from SEVERAL cuff readings.

        anchors: list of {"w": analysed window, "bp": {"sbp", "dbp", "map"},
        "t": minutes on any common clock, or None}. Uses the combination the
        training script's multi-reading study chose (stored in the model as
        'multi_calibration'); without it, the plain average. One anchor is
        ordinary calibration. ctx: multi_context(anchors, demo), to reuse.
        Returns {t: (value, q80, q90, method)}."""
        if len(anchors) == 1:
            r = self.predict_calibrated(w, demo, anchors[0]["w"], anchors[0]["bp"])
            return {t: tuple(v) + ("one reading",) for t, v in r.items()}
        ctx = ctx or self.multi_context(anchors, demo)
        sett = (self.m.get("multi_calibration") or {}).get("settings", {})
        s_now = self.state(w)
        s_all, dvec = ctx["s"], ctx["demo"]
        dist_all = shape_distance(s_now[None, :], s_all, shape_scale(self.m))
        dt_all = np.array([[abs(t_now - a["t"]) if (t_now is not None and a.get("t") is not None)
                            else np.nan for a in anchors]], float)
        out = {}
        for t in TARGETS:
            c = ctx["t"][t]
            use, k = c["use"], len(c["use"])
            if not k:
                out[t] = (np.nan, np.nan, np.nan, None)
                continue
            cf_now = (np.full(k, self.calfree_value(w, demo, t)) if c["how"] in ("offset", "mix")
                      else None)
            d_ia = self.change_batch(np.repeat(s_now[None, :], k, 0), s_all[use],
                                     np.repeat(dvec[None, :], k, 0), t, cf_now, c["cf_a"],
                                     ctx["cuff"][use])[None, :]
            st = sett.get(str(min(k, 3)), {}).get(t) if k > 1 else None
            if st is None:
                st = {"method": "average" if k > 1 else "one reading",
                      "params": {"weight": "none"}}
            p = dict(st["params"])
            dt = dt_all[:, use]
            if p.get("weight") == "time" and not np.isfinite(dt).any():
                p["weight"] = "none"      # no timestamps: equal weights
            val = float(combine_anchors(p, c["y_a"], d_ia, c["sxz"], c["sxx"],
                                        dist_all[:, use], dt)[0])
            qi = self.m["intervals"]["calibrated"][t]
            out[t] = (val, st.get("q80", qi["q80"]), st.get("q90", qi["q90"]),
                      st["method"])
        return out

    def _change(self, w, demo, cal_w, t, how, cal_bp=None):
        """Predicted change since the calibration reading, by strategy."""
        if how in ("delta", "delta_dz", "mix") and self.delta is not None:
            x = self.tracker_X(self.state(w), self.state(cal_w), self.demo_vec(demo),
                               cuff_vector(cal_bp))
            d = float(self.delta[t].predict(x)[0])
            if how == "delta_dz":
                # dead zone: keep the cuff value until the predicted change
                # is larger than the model's own noise
                tau = float(self.m.get("deadzone", {}).get(t, 0.0))
                d = math.copysign(max(abs(d) - tau, 0.0), d)
            if how == "mix":      # average of the tracker and the offset method
                d = 0.5 * (d + self.calfree_value(w, demo, t) - self.calfree_value(cal_w, demo, t))
            return d
        if how == "constant":
            return 0.0
        return self.calfree_value(w, demo, t) - self.calfree_value(cal_w, demo, t)

    def _stacked(self, w, demo, cal_w, cal_bp, t):
        """'Classify, then correct': linear layer over the calibrated
        estimate and the calibrated hypo/hypertension detectors'
        probabilities."""
        st = self.m["stacker"][t]
        base = cal_bp[t] + self._change(w, demo, cal_w, t, st.get("base", "delta"), cal_bp)
        z = [base]
        xc = np.r_[self.state(w) - self.state(cal_w), self.state(w), self.demo_vec(demo),
                   cal_bp["sbp"], cal_bp["dbp"], cal_bp["map"]]
        for k in st["detectors"]:
            d, tree = self.detectors[k]
            z.append(_sigmoid(float(tree.predict(xc[None, :])[0])))
        return float(Linear(st["model"]).predict(np.array(z)[None, :])[0])


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


def detect_events(model, w, demo, cal_w=None, cal_bp=None, prev_w=None):
    """Run the model's event detectors on one reading.

    Returns [(label, kind, probability, alarm)], kind = 'calfree' |
    'calibrated' | 'change'. Detectors whose inputs are missing (no
    calibration, no previous reading) are skipped."""
    out = []
    for key, (d, tree) in model.detectors.items():
        kind = d["inputs"]
        if kind == "calfree":
            x = model.calfree_inputs(w, demo)
        elif kind == "calibrated":
            if cal_w is None or not cal_bp or not all(
                    np.isfinite(cal_bp.get(t, np.nan)) for t in TARGETS):
                continue
            x = np.r_[model.state(w) - model.state(cal_w), model.state(w),
                      model.demo_vec(demo), cal_bp["sbp"], cal_bp["dbp"], cal_bp["map"]]
        elif kind == "change":
            if prev_w is None:
                continue
            x = model.delta_inputs(w, prev_w, demo)
        else:
            continue
        p = _sigmoid(float(tree.predict(x[None, :])[0]))
        out.append((d["label"], kind, p, p >= float(d["threshold"])))
    return out


# ============================================================ several cuff readings
# Combining several calibration readings (anchors). The training script's
# multi-reading study and the device use THIS code, so what was tested is
# what runs.
#
# Every anchor j gives its own estimate  y_j + g * d_ij  (cuff value plus the
# predicted change from that anchor to now, optionally scaled by a personal
# gain g), and the estimates are averaged with weights w_ij:
#   weight "none"   equal weights
#   weight "shape"  more weight to the anchor whose pulse shape is closest
#   weight "bp"     more weight to the anchor the model thinks is closest in BP
#                   (smallest predicted change)
#   weight "time"   more weight to the most recent anchor
# Gaussian kernel exp(-x^2 / 2h^2) on the distance x; h = None means equal.
# The personal gain is least squares of true vs predicted change between the
# anchors themselves, shrunk towards g0 with strength lam (mmHg^2).

MULTI_METHODS = ["cuff_only", "average", "closest_shape", "closest_bp", "recent",
                 "slope", "combined"]
MULTI_TEXT = {
    "cuff_only": "cuff values only (mean, no model)",
    "average": "average of the per-reading estimates",
    "closest_shape": "weighted: most similar pulse shape",
    "closest_bp": "weighted: closest predicted BP",
    "recent": "weighted: most recent reading",
    "slope": "personal slope (shrunk) + average",
    "combined": "personal slope + weighting",
    "auto": "best method, chosen on the other half",
}


def shape_scale(model_dict):
    """Robust per-input scale of the waveform state (from the training
    support), so a pulse-shape distance is not dominated by inputs in ms."""
    sup = model_dict.get("support", {})
    lo, hi = np.asarray(sup["p01"], float), np.asarray(sup["p99"], float)
    s = (hi - lo) / 4.65
    return np.where(np.isfinite(s) & (s > 1e-9), s, 1.0)


def shape_distance(s_now, s_anchor, scale):
    """RMS standardised difference over the inputs finite in both.
    s_now (n, p), s_anchor (k, p) -> (n, k)."""
    a = np.atleast_2d(s_now) / scale
    b = np.atleast_2d(s_anchor) / scale
    diff = a[:, None, :] - b[None, :, :]
    ok = np.isfinite(diff)
    cnt = ok.sum(-1)
    d = np.sqrt(np.where(ok, diff ** 2, 0.0).sum(-1) / np.maximum(cnt, 1))
    return np.where(cnt > 0, d, np.nan)


def pair_sums(y_a, d_aa):
    """Sums over every ordered pair of anchors (j -> l) of predicted change
    times true change, and of predicted change squared. d_aa[j, l] is the
    predicted change from anchor j to anchor l."""
    y_a = np.asarray(y_a, float)
    k = len(y_a)
    sxz = sxx = 0.0
    for j in range(k):
        for l in range(k):
            if j != l and np.isfinite(d_aa[j, l]) and np.isfinite(y_a[l] - y_a[j]):
                sxz += d_aa[j, l] * (y_a[l] - y_a[j])
                sxx += d_aa[j, l] ** 2
    return sxz, sxx


def gain_from_sums(sxz, sxx, lam, g0=1.0, lo=0.5, hi=3.0):
    sxz, sxx = np.asarray(sxz, float), np.asarray(sxx, float)
    if lam is None:
        return np.full(sxz.shape, float(g0))
    den = sxx + lam
    g = np.where(den > 0, (sxz + lam * g0) / np.where(den > 0, den, 1.0), g0)
    return np.clip(g, lo, hi)


def anchor_weights(kind, h, d_ia=None, dist_ia=None, dt_ia=None):
    ref = next(a for a in (d_ia, dist_ia, dt_ia) if a is not None)
    n, k = np.atleast_2d(ref).shape
    if kind in (None, "none") or h is None or not np.isfinite(h):
        return np.full((n, k), 1.0 / k)
    x = {"bp": None if d_ia is None else np.abs(np.atleast_2d(d_ia)),
         "shape": None if dist_ia is None else np.atleast_2d(dist_ia),
         "time": None if dt_ia is None else np.abs(np.atleast_2d(dt_ia))}[kind]
    if x is None:
        return np.full((n, k), 1.0 / k)
    x = np.asarray(x, float)
    bad = ~np.isfinite(x)
    if bad.any():                      # unknown distance: treat as the farthest
        fill = np.nanmax(np.where(bad, np.nan, x), axis=1, keepdims=True)
        x = np.where(bad, np.where(np.isfinite(fill), fill, 0.0), x)
    x2 = x ** 2
    x2 = x2 - x2.min(axis=1, keepdims=True)
    w = np.exp(-0.5 * x2 / float(h) ** 2)
    return w / w.sum(axis=1, keepdims=True)


def combine_anchors(p, y_a, d_ia, sxz=None, sxx=None, dist_ia=None, dt_ia=None):
    """Estimates for n readings from k anchors.

    p        method parameters: model (bool), weight, h, lam, g0
    y_a      (k,) or (n, k) cuff values of the anchors
    d_ia     (n, k) predicted change from anchor j to reading i
    sxz/sxx  pair sums (scalar or (n,)) for the personal gain
    dist_ia  (n, k) pulse-shape distance; dt_ia (n, k) minutes apart"""
    d_ia = np.atleast_2d(np.asarray(d_ia, float))
    n, k = d_ia.shape
    y_a = np.broadcast_to(np.asarray(y_a, float), (n, k))
    if not p.get("model", True):
        est = y_a
    else:
        g = np.ones(n)
        if p.get("lam") is not None and sxz is not None:
            g = np.broadcast_to(gain_from_sums(sxz, sxx, p["lam"], p.get("g0", 1.0)), (n,))
        est = y_a + g[:, None] * d_ia
    w = anchor_weights(p.get("weight", "none"), p.get("h"), d_ia, dist_ia, dt_ia)
    return (w * est).sum(axis=1)


def map_from(sbp, dbp):
    """Cuffs that report only SBP/DBP: the usual 1/3 form-factor estimate.
    The arterial-line MAP the model learned from is a true time average, so
    this is an approximation of the label, flagged where it is used."""
    return dbp + (sbp - dbp) / 3.0 if (np.isfinite(sbp) and np.isfinite(dbp)) else np.nan


def finite_or_none(v):
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else v
