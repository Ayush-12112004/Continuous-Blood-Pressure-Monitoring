"""
phone_bridge.py -- what the phone app (index.html) calls, through Pyodide.

It has no signal or model code of its own. A reading from the clip goes
through ppg_calib.windows_from_arrays and ppg_model.BPModel -- the same
functions the laptop's ppg_calib.py runs on a saved capture -- so the phone
and the laptop give the same numbers for the same reading.

Everything crosses the JavaScript boundary as JSON text.
"""

import json
import math

import numpy as np

import ppg_calib as pc
import ppg_model as pm

_MODEL = None


# ------------------------------------------------------------------ helpers
def _clean(v):
    """numpy / NaN -> plain JSON values (NaN and inf become null)."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return [_clean(x) for x in v.tolist()]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _nan(v):
    return np.nan if v is None else float(v)


def _opt(v):
    """An optional number from JavaScript: null / undefined / '' -> NaN."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return np.nan
    return f if math.isfinite(f) else np.nan


def _window(d, height_cm=None):
    """Stored reading (JSON) -> the analysed-window dict the model expects.
    The stiffness index depends on the profile height, so it is recomputed
    with the current height whenever the reading carries the peak times."""
    feats = {k: _nan(v) for k, v in (d.get("feats") or {}).items()}
    if height_cm is not None and "t_sys_peak_ms" in feats and "t_dia_peak_ms" in feats:
        feats["stiffness_index"] = pm.stiffness_index(feats, height_cm)
    tpl = d.get("template")
    return {"feats": feats, "template": None if tpl is None else np.asarray(tpl, float),
            "ok": True, "reason": None, "t0": 0.0, "quality": {}}


def versions():
    return json.dumps({"feature_version": pm.FEATURE_VERSION,
                       "signal_path": pm.SIGNAL_PATH,
                       "reject_text": pm.REJECT_TEXT,
                       "multi_text": getattr(pm, "MULTI_TEXT", {})})


# -------------------------------------------------------------------- model
def load_model(text):
    """Model JSON text -> loaded. Returns its description as JSON."""
    global _MODEL
    m = json.loads(text)
    if m.get("feature_version") != pm.FEATURE_VERSION:
        raise ValueError(f"model uses features '{m.get('feature_version')}', this app "
                         f"uses '{pm.FEATURE_VERSION}': update the .py files next to "
                         f"index.html")
    _MODEL = pm.BPModel(m)
    return json.dumps({"created": m.get("created"), "script": m.get("script"),
                       "feature_version": m.get("feature_version"),
                       "objective": m.get("objective"),
                       "trained_on": _clean(m.get("trained_on"))})


def model_loaded():
    return _MODEL is not None


# ----------------------------------------------------------------- analysis
def analyse(ir, red, fs, device_clipped=0, height_cm=None):
    """One clip reading -> quality verdict, features, beat template and a
    processed trace for display. ir / red: the clip's 100 Hz values."""
    ir = np.asarray(json.loads(ir) if isinstance(ir, str) else ir, float)
    red = np.asarray(json.loads(red) if isinstance(red, str) else red, float)
    fs = float(fs)
    h = _opt(height_cm)
    h = h if h > 0 else np.nan
    clipped = _opt(device_clipped)
    ws, chan = pc.windows_from_arrays(red, ir, fs, "dual", "auto", pm.WIN_S,
                                      device_clipped=int(clipped) if np.isfinite(clipped) else 0,
                                      height_cm=h, skip_s=0.0)
    if not ws:
        return json.dumps({"ok": False, "reason": "short",
                           "reason_text": "The reading is shorter than 30 s."})
    w = ws[0]                      # a clip reading is one window (ppg_model.WIN_S, 20 s)
    q = w.get("quality") or {}
    out = {"ok": bool(w["ok"]), "reason": w["reason"],
           "reason_text": pm.REJECT_TEXT.get(w["reason"], "") if w["reason"] else "",
           "channel": chan,
           "hr_bpm": q.get("hr_bpm"),
           "quality": {k: q.get(k) for k in ("consistency", "beats_kept", "beats_total",
                                              "harmonics", "artifact_pct", "hr_bpm",
                                              "sdnn_ms", "rmssd_ms")},
           "feats": w["feats"],
           "template": w["template"]}
    out["trace"] = _trace(red, ir, fs, chan) if w["template"] is not None else None
    return json.dumps(_clean(out))


def _trace(red, ir, fs, chan, out_fs=50.0):
    """The signal the features were measured on, for display: the chosen
    channel after the analysis band-pass (0.4-12 Hz), pulse pointing up, with
    the detected beats. Display only -- no number comes from here."""
    sig, _ = pc.choose_signal(red, ir, fs, "dual", chan)
    n = int(pm.WIN_S * fs)
    x = pm.to_analysis_rate(sig[:n], fs)
    sgn = pc.polarity(x, pm.MODEL_FS)
    res = pc.ensemble(sgn * x, pm.MODEL_FS)
    if res is None:
        return None
    step = int(round(pm.MODEL_FS / out_fs))
    y = res["x"][::step]
    scale = float(np.percentile(y, 98) - np.percentile(y, 2)) or 1.0
    return {"fs": pm.MODEL_FS / step, "y": np.round(y / scale, 4),
            "beats_s": np.round(res["peaks"] / pm.MODEL_FS, 3)}


# --------------------------------------------------------------- prediction
def _anchor(a, height_cm=None):
    bp = {"sbp": _nan(a["bp"].get("sbp")), "dbp": _nan(a["bp"].get("dbp"))}
    bp["map"] = _nan(a["bp"]["map"]) if a["bp"].get("map") is not None else \
        pm.map_from(bp["sbp"], bp["dbp"])
    return {"w": _window(a, height_cm), "bp": bp, "id": a["uid"],
            "t": None if a.get("t") is None else float(a["t"])}


def predict(items_json, demo_json, anchors_json):
    """BP for stored readings.

    items:   [{uid, t, feats, template}]       t = minutes since 2000-01-01, local time
    demo:    {age, sex, height_cm, weight_kg, htn, dm} (htn / dm: 1, 0 or null)
    anchors: [{uid, t, bp: {sbp, dbp}, feats, template}]   the cuff readings
    A reading that is itself a calibration reading is estimated from the
    others, never from its own cuff value (as the laptop's predict-ml does).
    Returns [{uid, calfree: {t: [value, q80]}, calibrated: {...} | null,
              n_cal, method: {t: name}, unfamiliar}]."""
    if _MODEL is None:
        raise RuntimeError("no model loaded")
    items = json.loads(items_json)
    demo = {k: v for k, v in json.loads(demo_json or "{}").items() if v not in (None, "")}
    height = float(demo["height_cm"]) if demo.get("height_cm") else None
    anchors = [_anchor(a, height) for a in json.loads(anchors_json or "[]")]
    ctx_all = _MODEL.multi_context(anchors, demo) if len(anchors) > 1 else None
    out = []
    for it in items:
        w = _window(it, height)
        use = [a for a in anchors if a["id"] != it["uid"]]
        if len(use) == len(anchors):
            ctx = ctx_all
        else:
            ctx = _MODEL.multi_context(use, demo) if len(use) > 1 else None
        cf = _MODEL.predict_calfree(w, demo)
        rec = {"uid": it["uid"], "n_cal": len(use),
               "calfree": {t: [cf[t][0], cf[t][1]] for t in pm.TARGETS},
               "calibrated": None, "method": None,
               "unfamiliar": len(_MODEL.unfamiliar(w))}
        if use:
            t_now = None if it.get("t") is None else float(it["t"])
            if len(use) > 1:
                ca = _MODEL.predict_multi(w, demo, use, t_now, ctx)
                rec["method"] = {t: ca[t][3] for t in pm.TARGETS}
            else:
                ca = _MODEL.predict_calibrated(w, demo, use[0]["w"], use[0]["bp"])
                rec["method"] = {t: "one reading" for t in pm.TARGETS}
            rec["calibrated"] = {t: [ca[t][0], ca[t][1]] for t in pm.TARGETS}
        out.append(rec)
    return json.dumps(_clean(out))
