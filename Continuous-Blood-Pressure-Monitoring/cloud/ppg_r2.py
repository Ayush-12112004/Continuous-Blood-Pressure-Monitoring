#!/usr/bin/env python3
"""
ppg_r2.py -- R-squared of the trained BP model on the held-out test patients,
overall and for each blood-pressure range.

    python ppg_r2.py vitaldb_features_part*.npz --model ppg_bp_model.json

Run it where you ran ppg_train.py (same feature files, same vitaldb_cache/
clinical table). It reuses ppg_train.py's own loading, quality filter, adult
filter and cuff-window choice, so it scores exactly the test windows the
training report scored, and it predicts with the SAVED model through
ppg_model.BPModel -- the code the phone runs. As a check it also prints the
MAE, which must match the training report of the same model file (for the
model trained before ppg_train 2.7: calibration-free 15.6 / 9.3 / 9.7,
calibrated 12.3 / 7.2 / 8.3 mmHg for SBP / DBP / MAP).

What is reported, for the true BP in each range (ranges from ppg_train):

  R2      1 - sum((y - p)^2) / sum((y - mean(y))^2), with mean(y) taken over
          the windows in that row. Above 0: better than predicting that row's
          own average. 0: no better. Below 0: worse.
          Inside one narrow range the true values hardly vary, so the
          denominator is small and R2 is strongly negative even when the
          errors are moderate -- that says the range is narrow, not only that
          the model is poor. The overall row is the meaningful R2.
  r2      squared correlation of predicted and true values: how much of the
          variation the predictions follow, ignoring a constant offset.
  MAE     mean absolute error, mmHg (the check against the report).

Modes: calibration-free (what the app shows without a cuff), calibrated with
one cuff reading (the calibrated method the model file names, as the app
uses it; in the test, the arterial
value of each patient's middle window plays the cuff reading and that window
is left out), and for comparison the cuff value carried forward (no model).

Writes r2_by_range.csv next to the model unless --out is given.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "core")):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, os.path.abspath(p))
import ppg_model as pm          # noqa: E402
import ppg_train as ptr         # noqa: E402   (same loading and selection as training)


def r2_stats(y, p):
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    n = len(y)
    if n < 3:
        return {"n": n, "R2": np.nan, "r2": np.nan, "MAE": np.nan}
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 1e-9 and np.std(y) > 1e-9 else np.nan
    return {"n": n, "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan,
            "r2": r * r if np.isfinite(r) else np.nan, "MAE": float(np.mean(np.abs(y - p)))}


def select_like_training(paths, clinical, min_age, keep_flipped, source="vitaldb"):
    """The windows ppg_train.main() keeps, in the same order; the test is
    that of one data source (VitalDB by default), as in ppg_train."""
    A = ptr.load_any(paths, 1, ".")
    keep = A["ok"] & np.all(np.isfinite(A["T"]), axis=1)
    for t in pm.TARGETS:
        keep &= np.isfinite(A[t])
    clin = ptr.load_clinical_table(clinical)
    ptr.attach_demographics(A, clin)
    src = np.asarray(A["source"]).astype(str)
    if clin is not None:
        age = A["D"][:, pm.DEMO_FEATURES.index("age")]
        keep &= np.where(src == "vitaldb", np.isfinite(age) & (age >= min_age),
                         ~(np.isfinite(age) & (age < min_age)))
    if not keep_flipped:
        keep &= A["Q"][:, 4] > 0
    keep &= src == source
    out = {k: A[k][keep] for k in ("caseid", "t0_s", "S", "T", "D", "test")}
    out["Y"] = {t: A[t][keep] for t in pm.TARGETS}
    return out


def calibrated_batch(model, s_now, s_cal, D, ycal, cf_now, cf_cal):
    y_cal = np.column_stack([ycal[t] for t in pm.TARGETS])     # the cuff values
    """BPModel.predict_calibrated for many windows at once (same arithmetic):
    the stacked layer where the model file uses it, otherwise its strategy
    (delta, delta with dead zone, offset or constant)."""
    m = model.m
    out = {}
    for t in pm.TARGETS:
        if m.get("calibrated_strategy", {}).get(t) != "stacked" or \
                t not in (m.get("stacker") or {}):
            out[t] = ycal[t] + model.change_batch(s_now, s_cal, D, t, cf_now[t], cf_cal[t], y_cal)
            continue
        st = m["stacker"][t]
        how = st.get("base", "delta")
        d = model.delta[t].predict(model.tracker_X(s_now, s_cal, D, y_cal))
        if how == "delta_dz":
            tau = float(m.get("deadzone", {}).get(t, 0.0))
            d = np.sign(d) * np.maximum(np.abs(d) - tau, 0.0)
        base = ycal[t] + d
        xc = np.c_[s_now - s_cal, s_now, D, ycal["sbp"], ycal["dbp"], ycal["map"]]
        Z = [base]
        for k in st["detectors"]:
            _, tree = model.detectors[k]
            Z.append(1.0 / (1.0 + np.exp(-tree.predict(xc))))
        out[t] = pm.Linear(st["model"]).predict(np.column_stack(Z))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="vitaldb_features_part*.npz (as for ppg_train.py)")
    ap.add_argument("--model", default="ppg_bp_model.json")
    ap.add_argument("--clinical", default=None, help="clinical table CSV (as for ppg_train.py)")
    ap.add_argument("--min-age", type=float, default=18)
    ap.add_argument("--keep-flipped", action="store_true")
    ap.add_argument("--out", default=None, help="CSV file (default: r2_by_range.csv)")
    ap.add_argument("--source", default="vitaldb",
                    help="whose held-out test patients to score (default vitaldb; "
                         "'mimic3' for the MIMIC-III ones)")
    args = ap.parse_args()

    import glob
    paths = []
    for p in args.inputs:                      # Windows' cmd does not expand *: do it here
        paths.extend(sorted(glob.glob(p)) or [p])
    model = pm.BPModel(args.model)
    m = model.m
    A = select_like_training(paths, args.clinical, args.min_age, args.keep_flipped, args.source)
    te = np.flatnonzero(A["test"])
    if not len(te):
        sys.exit("no held-out test windows in these files (split_test is false everywhere)")
    groups, t0 = A["caseid"], A["t0_s"]
    print(f"test set: {len(te)} windows, {len(np.unique(groups[te]))} patients")

    S, T, Y = A["S"], A["T"], A["Y"]
    D = model.demo_matrix(A["D"])            # this model's own demographic inputs
    state = model.state_batch(S, T)

    # calibration-free: the deployed models
    cf = {t: np.full(len(te), np.nan) for t in pm.TARGETS}
    for t in pm.TARGETS:
        cf[t] = model.calfree_batch(S[te], T[te], D[te], t)

    # calibrated: each test patient's middle window is the cuff reading
    cal = ptr.calibration_index(groups[te], t0[te], "middle")
    ci = np.array([cal[g] for g in groups[te]])            # position in te of the cuff window
    use = ci != np.arange(len(te))                          # the cuff window itself is not scored
    rows, crow = te[use], te[ci[use]]
    ycal = {t: Y[t][crow] for t in pm.TARGETS}
    pos = {r: i for i, r in enumerate(te)}                  # row -> position in te (for cf)
    ip, ic = np.array([pos[r] for r in rows]), np.array([pos[r] for r in crow])
    ca = calibrated_batch(model, state[rows], state[crow], D[rows], ycal,
                          {t: cf[t][ip] for t in pm.TARGETS}, {t: cf[t][ic] for t in pm.TARGETS})

    results = []
    for t in pm.TARGETS:
        bins = [("all", -1e9, 1e9)] + [(n, lo, hi) for n, lo, hi in ptr.BP_RANGES[t]]
        y_cf, y_ca = Y[t][te], Y[t][rows]
        for name, lo, hi in bins:
            a = (y_cf >= lo) & (y_cf < hi)
            b = (y_ca >= lo) & (y_ca < hi)
            rec = {"target": t.upper(), "range": name}
            for mode, (yy, pp) in (("calfree", (y_cf[a], cf[t][a])),
                                   ("calibrated", (y_ca[b], ca[t][b])),
                                   ("cuff_carried", (y_ca[b], ycal[t][b]))):
                st = r2_stats(yy, pp)
                for k, v in st.items():
                    rec[f"{mode}_{k}"] = v
            results.append(rec)

    # ---- print
    print("\nR2 = 1 - SSres/SStot within each row; r2 = squared correlation; MAE in mmHg\n")
    hdr = (f"{'':4} {'true BP range':24} | {'calibration-free':^26} | {'calibrated (1 cuff)':^26} | "
           f"{'cuff carried fwd':^16}")
    sub = (f"{'':4} {'':24} | {'n':>6} {'R2':>6} {'r2':>5} {'MAE':>6} | {'n':>6} {'R2':>6} {'r2':>5} "
           f"{'MAE':>6} | {'R2':>6} {'MAE':>7}")
    print(hdr)
    print(sub)
    last = None
    for r in results:
        if last and r["target"] != last:
            print("-" * len(sub))
        last = r["target"]
        f = lambda v, w, d: f"{v:{w}.{d}f}" if np.isfinite(v) else f"{'-':>{w}}"
        print(f"{r['target']:4} {r['range']:24} | {r['calfree_n']:6d} {f(r['calfree_R2'], 6, 2)} "
              f"{f(r['calfree_r2'], 5, 2)} {f(r['calfree_MAE'], 6, 1)} | {r['calibrated_n']:6d} "
              f"{f(r['calibrated_R2'], 6, 2)} {f(r['calibrated_r2'], 5, 2)} {f(r['calibrated_MAE'], 6, 1)} | "
              f"{f(r['cuff_carried_R2'], 6, 2)} {f(r['cuff_carried_MAE'], 7, 1)}")

    # ---- check against the training report
    tm = m.get("test_metrics", {})
    try:
        rep_cf = {t: tm["objective"]["calfree"][t][m["calfree_choice"][t]]["MAE"] for t in pm.TARGETS}
    except (KeyError, TypeError):
        rep_cf = {}
    def rep_cal(t):
        how = m.get("calibrated_strategy", {}).get(t)
        if how == "stacked":
            return tm.get("stacker", {}).get(t, {}).get("test_MAE")
        chosen = (m.get("chosen") or {}).get("calibrated", {}).get(t, how)
        key = chosen if str(chosen).startswith("delta_tail") else how
        return tm.get("calibrated", {}).get(key, {}).get(t, {}).get("MAE")
    rep_ca = {t: rep_cal(t) for t in pm.TARGETS}
    oth = (tm.get("other_sources") or {}).get(args.source)
    if args.source != (m.get("trained_on") or {}).get("test_source", "vitaldb"):
        # another source's test patients: the report's section for that source
        rep_cf = {t: oth["calfree"][t]["MAE"] for t in pm.TARGETS} if oth else {}
        rep_ca = ({t: oth["calibrated"][t][m.get("calibrated_strategy", {}).get(t, "delta")]["MAE"]
                   for t in pm.TARGETS if m.get("calibrated_strategy", {}).get(t)
                   in oth["calibrated"][t]} if oth else {})
    smooth = [t.upper() for t in pm.TARGETS if (m.get("smoothing_tau_min") or {}).get(t, 0) > 0
              and m.get("calibrated_strategy", {}).get(t) != "stacked"]
    print("\ncheck against the training report (overall MAE, mmHg):")
    for r in results:
        if r["range"] != "all":
            continue
        t = r["target"].lower()
        a, b = rep_cf.get(t), rep_ca.get(t)
        print(f"  {r['target']}: calibration-free {r['calfree_MAE']:.2f}"
              + (f" (report {a:.2f})" if a else "")
              + f", calibrated {r['calibrated_MAE']:.2f}" + (f" (report {b:.2f})" if b else ""))
    if smooth:
        print(f"  ({', '.join(smooth)}: the app also smooths calibrated estimates over time; "
              f"one reading at a time, as here, that is not applied)")

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.model)), "r2_by_range.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        w.writeheader()
        for r in results:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
