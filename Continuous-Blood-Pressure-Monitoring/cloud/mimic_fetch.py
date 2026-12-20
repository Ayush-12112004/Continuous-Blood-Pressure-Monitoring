#!/usr/bin/env python3
"""
mimic_fetch.py -- add ICU patients from the MIMIC-III Waveform Database
Matched Subset (PhysioNet, open access) to the training set: fingertip
pulse-oximeter PPG (PLETH) with a radial arterial line (ABP), cut, labelled
and turned into features exactly like vitaldb_fetch.py does for VitalDB.

Why: ICU patients have far more high and low blood pressure than VitalDB's
surgical patients, so the models see more of the extreme cases they get
wrong. Run it on YOUR PC, in the cloud folder (beside vitaldb_fetch.py):

    py -3 -m pip install -U wfdb numpy scipy pandas
    py -3 mimic_fetch.py --subjects 300        # a first batch (resumes)
    py -3 mimic_fetch.py --subjects 1500       # more, later
    py -3 ppg_train.py vitaldb_features_part*.npz mimic_features_part*.npz

It writes mimic_features_part1.npz, _part2.npz ... in the same format as
vitaldb_features_part*.npz (data source 'mimic3', patient ids 1,000,000 +
the MIMIC-III subject_id, so they never clash with VitalDB case ids).

Age, sex, hypertension and diabetes
-----------------------------------
The waveform files carry no demographics. They live in the MIMIC-III
Clinical Database, which is free but needs PhysioNet credentialed access
(an account, a short online course, and a data use agreement). With it,
download PATIENTS.csv.gz, ADMISSIONS.csv.gz and DIAGNOSES_ICD.csv.gz and
pass their folder:

    py -3 mimic_fetch.py --subjects 1500 --clinical-dir C:\\data\\mimic-iii-clinical

Then every patient gets age (at the recording), sex, hypertension (ICD-9
401-405) and diabetes (ICD-9 250) diagnoses; children are excluded by age.
Height and weight stay unknown (they are not in those tables).

Without it, those inputs are left unknown for MIMIC patients (the models
handle missing inputs), and neonates -- the waveform database also covers a
neonatal ICU -- are screened out by their vital signs: a patient whose
median heart rate is above 125 /min AND median systolic pressure below
80 mmHg is treated as a neonate and skipped. That rule is conservative for
adults but not perfect; the clinical tables are better.

How it works
------------
  * Patients are taken in a fixed random order. About 15 % of them, chosen
    by a hash of the subject id (so the choice never changes), are HELD-OUT
    TEST patients: never trained on, and scored separately by ppg_train.py.
  * Most patients have no PPG with an arterial line. So patients are first
    CHECKED in batches, many at a time (--screen-threads): each check is a
    few tiny downloads (the patient's file list, each recording's header and
    its layout header, which lists every signal the recording ever has).
    Results are kept in mimic_cache/screen.json.
  * Only patients that pass are fetched (--workers at a time, each with
    --threads parallel downloads): one request per segment header, one per
    window, over kept-alive connections.
  * A 30 s window every 3 minutes (as vitaldb_fetch.py), at most
    --max-windows per patient spread over all their recordings. Only the
    bytes of those windows are downloaded, not the whole multi-day files.
  * Labels from the arterial line, the PPG checks and the device feature
    pipeline are vitaldb_fetch.py's own functions, unchanged.
  * Resumable: progress is kept in mimic_cache/. Run the same command again
    to carry on, or with a larger --subjects to add more.

Data source (cite in your report):
  Moody B, Moody G, Villarroel M, Clifford GD, Silva I. MIMIC-III Waveform
  Database Matched Subset (version 1.0). PhysioNet (2020).
  https://doi.org/10.13026/c2294b
  Johnson AEW, Pollard TJ, Shen L, et al. MIMIC-III, a freely accessible
  critical care database. Sci Data 3, 160035 (2016).
License: Open Data Commons Open Database License v1.0.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

_HERE = os.path.dirname(os.path.abspath(__file__))
_CORE = os.path.join(_HERE, "..", "core")
if os.path.isdir(_CORE):
    sys.path.insert(0, os.path.abspath(_CORE))
sys.path.insert(0, _HERE)

import numpy as np
import vitaldb_fetch as vf          # labelling, PPG checks, resampling, features

SCRIPT_VERSION = "mimic_fetch 1.2 2026-12-17"
DB = "mimic3wdb-matched/1.0"
BASE_URL = "https://physionet.org/files/" + DB
SOURCE = "mimic3"
ID_OFFSET = 1_000_000                # patient id = ID_OFFSET + subject_id
PPG_NAME = "PLETH"
ABP_NAMES = ("ABP", "ART")
FS_OUT = vf.FS_OUT
NEONATE_HR, NEONATE_SBP = 125.0, 80.0


# ============================================================ reading (fast)
# Everything is read with plain HTTP range requests over kept-alive
# connections: one request per header, one per 30 s window. (The wfdb package
# reads a segment's header again for every window and opens a new connection
# each time, which made the first version slow.) WFDB formats 80 (MIMIC-III)
# and 16 are decoded here; anything else falls back to the wfdb package.
import re
import threading

_tls = threading.local()


class NotFound(Exception):
    pass


def _session():
    s_ = getattr(_tls, "session", None)
    if s_ is None:
        import requests
        from requests.adapters import HTTPAdapter
        s_ = requests.Session()
        s_.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=32))
        s_.headers["User-Agent"] = f"{SCRIPT_VERSION} (research use)"
        _tls.session = s_
    return s_


def _http(url, rng=None, tries=6):
    """GET with retries and back-off (PhysioNet sometimes answers 429/503)."""
    last = None
    for k in range(tries):
        try:
            h = {"Accept-Encoding": "identity"}
            if rng is not None:
                h["Range"] = f"bytes={rng[0]}-{rng[0] + rng[1] - 1}"
            r = _session().get(url, headers=h, timeout=60)
            if r.status_code == 404:
                raise NotFound(url)
            if r.status_code in (429, 500, 502, 503, 504):
                raise IOError(f"HTTP {r.status_code}")
            r.raise_for_status()
            data = r.content
            if rng is not None and r.status_code == 200:      # range ignored
                data = data[rng[0]:rng[0] + rng[1]]
            return data
        except NotFound:
            raise
        except Exception as e:
            last = e
            _RETRIES[0] += 1
            time.sleep(min(30, 1.5 * 2 ** k))
    raise IOError(f"{url}: {last}")


_RETRIES = [0]          # retried requests in this process (PhysioNet busy or throttling)


class Store:
    """The database, remote (PhysioNet) or a local copy with the same layout."""

    def __init__(self, local=None, base=None):
        self.local = local
        self.base = base or BASE_URL

    def text(self, rel):
        if self.local:
            p = os.path.join(self.local, rel)
            if not os.path.exists(p):
                raise NotFound(p)
            with open(p) as fh:
                return fh.read()
        return _http(f"{self.base}/{rel}").decode("utf-8", "replace")

    def bytes(self, rel, start, length):
        if self.local:
            with open(os.path.join(self.local, rel), "rb") as fh:
                fh.seek(start)
                return fh.read(length)
        return _http(f"{self.base}/{rel}", (start, length))


def list_subjects(cache, local):
    """['p00/p000020/', ...] from the database's RECORDS file (cached)."""
    if local:
        out = []
        for top in sorted(os.listdir(local)):
            p = os.path.join(local, top)
            if os.path.isdir(p) and top.startswith("p"):
                out += [f"{top}/{s}/" for s in sorted(os.listdir(p))
                        if os.path.isdir(os.path.join(p, s))]
        return out
    path = os.path.join(cache, "RECORDS.txt")
    if not os.path.exists(path):
        txt = Store(None, getattr(list_subjects, "base", None)).text("RECORDS")
        with open(path, "w") as fh:
            fh.write(txt)
    with open(path) as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def subject_records(store, subdir):
    """Waveform records of one subject: 'pNNNNNN-YYYY-MM-DD-hh-mm'. The
    subject's RECORDS file also lists numerics records (ending in 'n') and
    every segment of every recording ('3314767_0001' ...); those are read
    through their recording, not on their own."""
    names = [ln.strip() for ln in store.text(subdir + "RECORDS").splitlines() if ln.strip()]
    return [r for r in names if r.startswith("p") and "-" in r and not r.endswith("n")]


def sid_of(subdir):
    return int(subdir.strip("/").split("/")[-1][1:])


def is_test(sid, pct):
    h = int(hashlib.sha1(f"mimic3-{sid}".encode()).hexdigest(), 16)
    return (h % 1000) < pct * 10


def record_start(name):
    """Surrogate start time from 'p000020-2183-04-28-17-47' (None if absent)."""
    try:
        parts = name.split("-")
        return datetime(int(parts[1]), int(parts[2]), int(parts[3]),
                        int(parts[4]), int(parts[5]))
    except Exception:
        return None


def parse_header(txt):
    """A WFDB header: {'fs', 'nsamp', 'segs': [(name, length)] for a
    multi-segment record (else None), 'sigs': [{file, fmt, spf, off, gain,
    base, name}]}."""
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    rec = lines[0].split()
    nseg = int(rec[0].split("/")[1]) if "/" in rec[0] else None
    nsig = int(rec[1]) if len(rec) > 1 else 0
    fs = float(re.split(r"[/(]", rec[2])[0]) if len(rec) > 2 else 250.0
    nsamp = int(rec[3]) if len(rec) > 3 else 0
    if nseg:
        segs = []
        for ln in lines[1:1 + nseg]:
            t_ = ln.split()
            segs.append((t_[0], int(t_[1])))
        return {"fs": fs, "nsamp": nsamp, "segs": segs, "sigs": []}
    sigs = []
    for ln in lines[1:1 + nsig]:
        t_ = ln.split()
        m = re.match(r"(\d+)(x\d+)?(:\d+)?(\+\d+)?", t_[1])
        gain, base = 200.0, None
        if len(t_) > 2:
            g = re.match(r"([-+0-9.eE]+)(\(([-+0-9]+)\))?", t_[2])
            if g:
                gain = float(g.group(1)) or 200.0
                base = int(g.group(3)) if g.group(3) else None
        adczero = int(t_[4]) if len(t_) > 4 else 0
        sigs.append({"file": t_[0], "fmt": int(m.group(1)),
                     "spf": int(m.group(2)[1:]) if m.group(2) else 1,
                     "off": int(m.group(4)[1:]) if m.group(4) else 0,
                     "gain": gain, "base": adczero if base is None else base,
                     "name": " ".join(t_[8:]) if len(t_) > 8 else f"sig{len(sigs)}"})
    return {"fs": fs, "nsamp": nsamp, "segs": None, "sigs": sigs}


def _has_both(names):
    names = list(names or [])
    abp = next((a for a in ABP_NAMES if a in names), None)
    return (PPG_NAME, abp) if (PPG_NAME in names and abp) else None


def read_window(store, subdir, rec, hdr, s, n, names):
    """Physical values of signals `names` for samples [s, s+n) of a
    single-segment record (or a segment) with parsed header `hdr`."""
    sigs = hdr["sigs"]
    by_file = {}
    for i, sg in enumerate(sigs):
        by_file.setdefault(sg["file"], []).append(i)
    out, raw_cache = {}, {}
    for nm in names:
        i = next(k for k, sg in enumerate(sigs) if sg["name"] == nm)
        grp = by_file[sigs[i]["file"]]
        fmt = sigs[i]["fmt"]
        if fmt not in (80, 16) or any(sigs[j]["fmt"] != fmt or sigs[j]["spf"] != 1 for j in grp):
            import wfdb                       # rare formats: the wfdb package
            r = (wfdb.rdrecord(os.path.join(store.local, subdir, rec), sampfrom=s, sampto=s + n,
                               channel_names=[nm]) if store.local else
                 wfdb.rdrecord(rec, pn_dir=f"{DB}/{subdir.strip('/')}", sampfrom=s,
                               sampto=s + n, channel_names=[nm]))
            out[nm] = np.asarray(r.p_signal[:, 0], float)
            continue
        bps = 1 if fmt == 80 else 2
        frame = bps * len(grp)
        key = sigs[i]["file"]
        if key not in raw_cache:
            raw_cache[key] = store.bytes(subdir + key, sigs[grp[0]]["off"] + s * frame, n * frame)
        raw = raw_cache[key]
        if fmt == 80:                # 8-bit offset binary; -128 = no sample
            d = np.frombuffer(raw, np.uint8).astype(np.int16) - 128
            bad = -128
        else:                        # 16-bit little-endian; -32768 = no sample
            d = np.frombuffer(raw[:len(raw) // 2 * 2], "<i2").astype(np.int32)
            bad = -32768
        d = d[:(len(d) // len(grp)) * len(grp)].reshape(-1, len(grp))
        col = d[:, grp.index(i)].astype(float)
        col[col == bad] = np.nan
        out[nm] = (col - sigs[i]["base"]) / sigs[i]["gain"]
    return out


# ============================================================ screening
def screen_subject(subdir, local, min_len_s, base=None):
    """Which recordings of a subject may hold PLETH with an arterial line:
    a few small downloads (the subject's RECORDS file, each recording's
    header and its layout header, which lists every signal the recording
    ever has). Returns [{rec, fs, segs: [[segment, start in record, length]]}]."""
    store = Store(local, base)
    out = []
    for rec in subject_records(store, subdir):
        h = parse_header(store.text(subdir + rec + ".hea"))
        if h["segs"] is None:                         # single-segment record
            if _has_both(s_["name"] for s_ in h["sigs"]) and h["nsamp"] >= min_len_s * h["fs"]:
                out.append({"rec": rec, "fs": h["fs"], "segs": [[rec, 0, h["nsamp"]]]})
            continue
        lay = [sg for sg, _ in h["segs"] if sg.endswith("_layout")]
        if lay:
            lh = parse_header(store.text(subdir + lay[0] + ".hea"))
            if not _has_both(s_["name"] for s_ in lh["sigs"]):
                continue
        segs, pos = [], 0
        for sg, ln in h["segs"]:
            if sg != "~" and not sg.endswith("_layout") and ln >= min_len_s * h["fs"]:
                segs.append([sg, pos, ln])
            pos += ln
        if segs:
            out.append({"rec": rec, "fs": h["fs"], "segs": segs})
    return out


def _screen_job(args_):
    subdir, local, min_len_s, base = args_
    try:
        return subdir, "ok", screen_subject(subdir, local, min_len_s, base)
    except Exception as e:
        return subdir, "error", f"{type(e).__name__}: {e}"


# ============================================================ one subject
def _spread_order(n):
    """0..n-1 in an order whose every prefix is spread over the whole range,
    so stopping early still leaves windows from the whole recording."""
    return list(np.argsort((np.arange(n) * 0.6180339887498949) % 1.0, kind="stable"))


def process_subject(subdir, recs, opts, dob=None):
    """Returns (subdir, status, payload): 'ok' | 'skip' | 'error'.
    recs: this subject's screening result; dob: birth date from the clinical
    tables, to skip children before downloading any waveform."""
    from concurrent.futures import ThreadPoolExecutor
    warnings.simplefilter("ignore")
    t_start = time.time()
    sid = sid_of(subdir)
    store = Store(opts["local"], opts.get("base"))
    starts = [t for t in (record_start(r["rec"]) for r in recs) if t is not None]
    t_first = min(starts) if starts else None
    if dob is not None and t_first is not None and age_at({"dob": dob}, t_first) < opts["min_age"]:
        return subdir, "skip", f"age {age_at({'dob': dob}, t_first):.0f}"
    cand = []
    for r in recs:
        t_rec = record_start(r["rec"])
        fs = float(r["fs"])
        n_win, step = int(opts["win"] * fs), int(opts["period"] * fs)
        for seg, pos, ln in r["segs"]:
            for s_ in range(0, int(ln) - n_win + 1, step):
                cand.append((t_rec, r["rec"], seg, s_, int(pos) + s_, fs))
    if not cand:
        return subdir, "skip", "no PLETH with an arterial line"
    cand.sort(key=lambda c: ((c[0] or datetime(1, 1, 1)), c[4]))
    want = min(len(cand), 2 * opts["max_windows"])
    pick = list(np.unique(np.round(np.linspace(0, len(cand) - 1, want)).astype(int)))
    pick = [pick[j] for j in _spread_order(len(pick))]
    seg_hdr, lock = {}, threading.Lock()

    def header_of(seg):
        with lock:
            if seg in seg_hdr:
                return seg_hdr[seg]
        h = parse_header(store.text(subdir + seg + ".hea"))
        with lock:
            seg_hdr[seg] = h
        return h

    def one(i):
        t_rec, rec, seg, s_, s_rec, fs = cand[i]
        h = header_of(seg)
        both = _has_both(sg["name"] for sg in h["sigs"])
        if both is None:
            return i, None, "segment_without_ppg_or_abp", None
        n_win = int(opts["win"] * fs)
        sig = read_window(store, subdir, seg, h, s_, n_win, both)
        ppg, abp = sig[both[0]], sig[both[1]]
        if len(ppg) < n_win or len(abp) < n_win:
            return i, None, "short_read", None
        lab, why = vf.label_abp(abp, fs, None)
        if lab is None:
            return i, None, why, None
        why = vf.ppg_precheck(ppg, fs, lab["hr_abp"])
        if why != "ok":
            return i, None, why, None
        t0 = s_rec / fs
        if t_rec is not None and t_first is not None:
            t0 += (t_rec - t_first).total_seconds()
        lab["t0_s"] = t0
        return i, lab, "ok", vf.decimate_to(ppg, fs, FS_OUT)

    try:
        reasons, got = {}, []
        with ThreadPoolExecutor(max_workers=max(1, opts["threads"])) as ex:
            k, chunk = 0, max(1, opts["threads"]) * 2
            while k < len(pick) and len(got) < opts["max_windows"]:
                for i, lab, why, ppg in ex.map(one, pick[k:k + chunk]):
                    reasons[why] = reasons.get(why, 0) + 1
                    if lab is not None:
                        got.append((i, lab, ppg))
                k += chunk
        if not got:
            return subdir, "skip", {"reason": "no usable windows", "reasons": reasons}
        got = sorted(got, key=lambda g: g[0])[:opts["max_windows"]]
        rows = [g[1] for g in got]
        ppgs = [g[2] for g in got]
        out = {"sid": sid, "rows": rows, "reasons": reasons,
               "median_hr": float(np.median([r_["hr_abp"] for r_ in rows])),
               "median_sbp": float(np.median([r_["sbp"] for r_ in rows])),
               "first_record": t_first.isoformat() if t_first else None,
               "elapsed_s": time.time() - t_start}
        L = int(round(opts["win"] * FS_OUT))
        P = np.zeros((len(ppgs), L), np.int16)
        sc = np.zeros(len(ppgs), np.float32)
        of = np.zeros(len(ppgs), np.float32)
        for i, p_ in enumerate(ppgs):
            p_ = p_[:L] if len(p_) >= L else np.pad(p_, (0, L - len(p_)), mode="edge")
            P[i], sc[i], of[i] = vf.quantise(p_)
        out["ppg"], out["ppg_scale"], out["ppg_offset"] = P, sc, of
        return subdir, "ok", out
    except MemoryError:
        return subdir, "error", "MemoryError (try --workers 1)"
    except (IOError, OSError) as e:                       # network: retried next run
        return subdir, "error", f"{type(e).__name__}: {e}"
    except Exception as e:
        return subdir, "skip", f"{type(e).__name__}: {e}\n" + traceback.format_exc()


# ============================================================ clinical tables
def load_clinical(clinical_dir, demographics_csv):
    """subject_id -> {age_at: callable(datetime) -> age, sex_male, htn, dm,
    height_cm, weight_kg}; empty without either source."""
    import pandas as pd
    out = {}
    if demographics_csv:
        df = pd.read_csv(demographics_csv)
        df.columns = [c.lower() for c in df.columns]
        for _, r in df.iterrows():
            sx = str(r.get("sex", "")).upper()[:1]
            out[int(r["subject_id"])] = {
                "age": float(r["age"]) if "age" in r and pd.notna(r["age"]) else np.nan,
                "sex_male": 1.0 if sx == "M" else (0.0 if sx == "F" else np.nan),
                "height_cm": float(r.get("height_cm", np.nan)),
                "weight_kg": float(r.get("weight_kg", np.nan)),
                "htn": float(r.get("htn", np.nan)), "dm": float(r.get("dm", np.nan)),
                "dob": None}
        return out
    if not clinical_dir:
        return out

    def rd(name):
        for ext in (".csv.gz", ".csv"):
            p = os.path.join(clinical_dir, name + ext)
            if os.path.exists(p):
                d = pd.read_csv(p, low_memory=False)
                d.columns = [c.upper() for c in d.columns]
                return d
        raise SystemExit(f"{name}.csv(.gz) not found in {clinical_dir}")
    pat = rd("PATIENTS")
    dia = rd("DIAGNOSES_ICD")
    dia["ICD9_CODE"] = dia["ICD9_CODE"].astype(str)
    htn = set(dia.loc[dia["ICD9_CODE"].str[:3].isin(["401", "402", "403", "404", "405"]),
                      "SUBJECT_ID"].astype(int))
    dm = set(dia.loc[dia["ICD9_CODE"].str[:3] == "250", "SUBJECT_ID"].astype(int))
    known = set(dia["SUBJECT_ID"].astype(int))
    for _, r in pat.iterrows():
        sid = int(r["SUBJECT_ID"])
        try:
            dob = pd.Timestamp(r["DOB"]).to_pydatetime()
        except Exception:
            dob = None
        sx = str(r.get("GENDER", "")).upper()[:1]
        out[sid] = {"age": np.nan, "dob": dob,
                    "sex_male": 1.0 if sx == "M" else (0.0 if sx == "F" else np.nan),
                    "height_cm": np.nan, "weight_kg": np.nan,
                    "htn": (1.0 if sid in htn else 0.0) if sid in known else np.nan,
                    "dm": (1.0 if sid in dm else 0.0) if sid in known else np.nan}
    return out


def age_at(c, when):
    """Age in years at a datetime. MIMIC-III shifts the birth date of
    patients over 89 by 300 years, so ages above 89 are set to 90."""
    if c is None:
        return np.nan
    if c.get("dob") is None or when is None:
        return c.get("age", np.nan)
    a = (when - c["dob"]).days / 365.25
    return 90.0 if a > 89 else float(a)


# ============================================================ features + packing
def featurize_subject(payload, clin_row):
    """Device feature pipeline (vitaldb_fetch's) on one subject's windows."""
    h = clin_row.get("height_cm") if clin_row else np.nan
    h = float(h) if h is not None and np.isfinite(h) else None
    return [vf._feat_job((payload["ppg"][i], payload["ppg_scale"][i],
                          payload["ppg_offset"][i], h)) for i in range(len(payload["ppg"]))]


def pack(cache, clin, prefix, part_mb, args):
    """Feature files in vitaldb_fetch's format, source 'mimic3'."""
    import ppg_model as pm
    status = _load_json(os.path.join(cache, "status.json"), {})
    sub_dir = os.path.join(cache, "subjects")
    ok = sorted(int(k) for k, v in status.items() if v.get("status") == "ok")
    out_dir = os.path.dirname(os.path.abspath(prefix))
    for old in os.listdir(out_dir):
        if old.startswith(os.path.basename(prefix) + "_part") and old.endswith(".npz"):
            os.remove(os.path.join(out_dir, old))
    if not ok:
        print("nothing to write yet")
        return []
    groups, cur, mb = [], [], 0.0
    for sid in ok:
        f = os.path.join(sub_dir, f"s_{sid:06d}.npz")
        if not os.path.exists(f):
            continue
        m = os.path.getsize(f) / 1e6
        if cur and mb + m > part_mb * 4:
            groups.append(cur)
            cur, mb = [], 0.0
        cur.append(sid)
        mb += m
    if cur:
        groups.append(cur)
    written, tot_w = [], 0
    labels = ["t0_s", "sbp", "dbp", "map", "hr_abp", "sbp_sd", "n_beats"]
    for gi, sids in enumerate(groups, 1):
        acc = {k: [] for k in labels + ["caseid", "split_test", "D", "ok", "reason", "S", "T", "Q"]}
        case = {"caseid": [], "htn": [], "dm": [], "age": []}
        for sid in sids:
            f = os.path.join(sub_dir, f"s_{sid:06d}.npz")
            d = np.load(f, allow_pickle=False)
            n = len(d["sbp"])
            c = clin.get(sid)
            first = status[str(sid)].get("first_record")
            age = age_at(c, datetime.fromisoformat(first) if first else None) if c else np.nan
            demo = {"age": age, "sex_male": (c or {}).get("sex_male", np.nan),
                    "height_cm": (c or {}).get("height_cm", np.nan),
                    "weight_kg": (c or {}).get("weight_kg", np.nan),
                    "htn": (c or {}).get("htn", np.nan), "dm": (c or {}).get("dm", np.nan)}
            dv = pm.demo_vector({k: (None if not np.isfinite(v) else v) for k, v in demo.items()})
            for k in labels:
                acc[k].append(d[k].astype(np.float32))
            acc["caseid"].append(np.full(n, ID_OFFSET + sid, np.int32))
            acc["split_test"].append(np.full(n, 1 if status[str(sid)].get("split") == "test"
                                             else 0, np.uint8))
            acc["D"].append(np.tile(dv, (n, 1)))
            for k in ("ok", "reason", "S", "T", "Q"):
                acc[k].append(d[k])
            case["caseid"].append(ID_OFFSET + sid)
            case["htn"].append(demo["htn"])
            case["dm"].append(demo["dm"])
            case["age"].append(age)
        out = {k: np.concatenate(v) if k != "D" else np.vstack(v).astype(np.float32)
               for k, v in acc.items()}
        n = len(out["caseid"])
        for k in ("sbp_mon", "dbp_mon", "map_mon"):
            out[k] = np.full(n, np.nan, np.float32)
        out.update({
            "batch": np.full(n, 1000 + gi, np.int16),
            "shape_names": np.array(pm.SHAPE_FEATURES),
            "demo_names": np.array(pm.DEMO_FEATURES),
            "q_names": np.array(vf.Q_NAMES),
            "feature_version": np.array(pm.FEATURE_VERSION),
            "n_template": np.int32(pm.N_TEMPLATE),
            "download_outcomes": np.array(json.dumps({})),
            "case_caseid": np.array(case["caseid"], np.int32),
            "case_preop_htn": np.array(case["htn"], np.float32),
            "case_preop_dm": np.array(case["dm"], np.float32),
            "case_age": np.array(case["age"], np.float32),
            "source": np.array(SOURCE),
            "fs": np.float32(FS_OUT), "win_s": np.float32(args.win),
            "period_s": np.float32(args.period),
            "meta": np.array(json.dumps({"script": SCRIPT_VERSION, "database": DB,
                                         "created": datetime.now().isoformat(timespec="seconds"),
                                         "part": gi, "parts": len(groups)})),
        })
        name = f"{prefix}_part{gi}.npz"
        np.savez_compressed(name, **out)
        written.append(name)
        tot_w += n
        print(f"  wrote {name}: {len(sids)} patients, {n} windows, "
              f"{os.path.getsize(name) / 1e6:.1f} MB")
    return written


def _load_json(p, default):
    try:
        with open(p) as fh:
            return json.load(fh)
    except Exception:
        return default


def _save_json(p, obj):
    with open(p + ".tmp", "w") as fh:
        json.dump(obj, fh)
    os.replace(p + ".tmp", p)


def bp_summary(cache):
    """Windows by true BP range, to see how many extreme readings were added."""
    sub_dir = os.path.join(cache, "subjects")
    s, d = [], []
    for f in os.listdir(sub_dir):
        if f.endswith(".npz"):
            z = np.load(os.path.join(sub_dir, f))
            s.append(z["sbp"])
            d.append(z["dbp"])
    if not s:
        return
    s, d = np.concatenate(s), np.concatenate(d)
    print(f"\n  windows by systolic BP ({len(s)} windows):")
    for lab, lo, hi in (("< 90", 0, 90), ("90-119", 90, 120), ("120-139", 120, 140),
                        ("140-159", 140, 160), (">= 160", 160, 1e9)):
        m = (s >= lo) & (s < hi)
        print(f"    {lab:8s} {m.sum():7d}  ({100 * m.mean():.1f} %)")
    print(f"  diastolic < 50: {100 * np.mean(d < 50):.1f} %, >= 90: {100 * np.mean(d >= 90):.1f} %")


# ============================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", type=int, default=300,
                    help="usable patients to have in total (resumes; raise it to add more)")
    ap.add_argument("--test-pct", type=float, default=15.0,
                    help="share of patients held out as test, %% (fixed per patient)")
    ap.add_argument("--win", type=float, default=30.0, help="window length, s (as VitalDB)")
    ap.add_argument("--period", type=float, default=180.0, help="one window every ... s")
    ap.add_argument("--max-windows", type=int, default=60, help="per patient")
    ap.add_argument("--workers", type=int, default=4, help="patients downloaded in parallel")
    ap.add_argument("--threads", type=int, default=6,
                    help="downloads in parallel within one patient (default 6)")
    ap.add_argument("--screen-threads", type=int, default=12,
                    help="patients checked in parallel for PLETH + arterial line (default 12)")
    ap.add_argument("--screen-batch", type=int, default=400,
                    help="patients checked per screening round")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--clinical-dir", default=None,
                    help="folder with MIMIC-III clinical PATIENTS / ADMISSIONS / "
                         "DIAGNOSES_ICD .csv(.gz) (credentialed access): age, sex, "
                         "hypertension, diabetes")
    ap.add_argument("--demographics", default=None,
                    help="instead: a CSV with subject_id, age, sex, height_cm, "
                         "weight_kg, htn, dm (any column may be missing)")
    ap.add_argument("--min-age", type=float, default=18)
    ap.add_argument("--extremes-only", action="store_true",
                    help="keep only patients with at least one window of SBP < 90 or "
                         ">= 140 (or DBP < 50 or >= 90); all their windows are kept")
    ap.add_argument("--out", default="mimic_features", help="output prefix")
    ap.add_argument("--cache", default="mimic_cache")
    ap.add_argument("--part-mb", type=float, default=20.0)
    ap.add_argument("--pack", action="store_true", help="only rewrite the output files")
    ap.add_argument("--retry-skipped", action="store_true")
    ap.add_argument("--local", default=None,
                    help="testing: read the database from a local copy with the same layout")
    ap.add_argument("--base-url", default=None, help=argparse.SUPPRESS)   # testing
    args = ap.parse_args()
    try:
        import wfdb  # noqa: F401
    except ImportError:
        sys.exit("needs the wfdb package:  py -3 -m pip install -U wfdb")

    os.makedirs(os.path.join(args.cache, "subjects"), exist_ok=True)
    status_path = os.path.join(args.cache, "status.json")
    status = _load_json(status_path, {})
    clin = load_clinical(args.clinical_dir, args.demographics)
    print(f"{SCRIPT_VERSION}\n  clinical data: "
          + (f"{len(clin)} patients" if clin else "none (age, sex, history unknown; "
             "neonates screened by vital signs)"))
    if not args.pack:
        list_subjects.base = args.base_url
        subs = list_subjects(args.cache, args.local)
        order = [subs[i] for i in np.random.default_rng(args.seed).permutation(len(subs))]
        n_ok = lambda: sum(1 for v in status.values() if v["status"] == "ok")
        todo = [s_ for s_ in order if str(sid_of(s_)) not in status
                or status[str(sid_of(s_))]["status"] == "error"
                or (args.retry_skipped and status[str(sid_of(s_))]["status"] == "skip")]
        screen_path = os.path.join(args.cache, "screen.json")
        screen = _load_json(screen_path, {})
        n_pos = sum(1 for v in screen.values() if v)
        print(f"  {len(subs)} patients in the database; {n_ok()} usable done; "
              f"target {args.subjects}; {len(screen)} checked so far ({n_pos} with PLETH + "
              f"an arterial line)")
        opts = {"win": args.win, "period": args.period, "max_windows": args.max_windows,
                "local": args.local, "min_age": args.min_age, "threads": args.threads,
                "base": args.base_url}
        unscreened = [s_ for s_ in todo if str(sid_of(s_)) not in screen]

        def screen_more():
            """Check the next batch of patients for PLETH + an arterial line
            (a few small downloads each, many patients at once)."""
            from concurrent.futures import ThreadPoolExecutor
            batch = [unscreened.pop(0) for _ in range(min(args.screen_batch, len(unscreened)))]
            if not batch:
                return 0
            t_s, found = time.time(), 0
            with ThreadPoolExecutor(max_workers=max(1, args.screen_threads)) as tp:
                for subdir, st, res in tp.map(_screen_job, [(b, args.local, args.win, args.base_url)
                                                             for b in batch]):
                    if st == "ok":
                        screen[str(sid_of(subdir))] = res
                        if res:
                            found += 1
                        else:
                            status[str(sid_of(subdir))] = {"status": "skip",
                                                           "why": "no PLETH with an arterial line"}
            _save_json(screen_path, screen)
            _save_json(status_path, status)
            left = len(unscreened)
            print(f"  checked {len(batch)} patients in {time.time() - t_s:.0f} s: {found} have "
                  f"PLETH + an arterial line ({left} not checked yet)"
                  + (f"; {_RETRIES[0]} requests retried so far -- if this keeps growing, "
                     f"PhysioNet is throttling: lower --screen-threads" if _RETRIES[0] > 20 else ""))
            return len(batch)

        def ready():
            return [s_ for s_ in todo if screen.get(str(sid_of(s_)))
                    and (str(sid_of(s_)) not in status or status[str(sid_of(s_))]["status"]
                         == "error" or args.retry_skipped)]

        queue = ready()
        done_here = set()
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
            running = {}
            while True:
                while len(running) < max(1, args.workers) and n_ok() + len(running) < args.subjects:
                    queue = [q for q in queue if q not in done_here and q not in running.values()]
                    if not queue:
                        if not unscreened:
                            break
                        screen_more()
                        queue = [q for q in ready() if q not in done_here
                                 and q not in running.values()]
                        continue
                    nxt = queue.pop(0)
                    done_here.add(nxt)
                    running[ex.submit(process_subject, nxt, screen[str(sid_of(nxt))], opts,
                                      (clin.get(sid_of(nxt)) or {}).get("dob"))] = nxt
                if not running:
                    break
                fut = next(as_completed(list(running)))
                subdir = running.pop(fut)
                sid = sid_of(subdir)
                _, st, payload = fut.result()
                if st == "ok":
                    rows = payload["rows"]
                    c = clin.get(sid)
                    first = payload["first_record"]
                    age = age_at(c, datetime.fromisoformat(first) if first else None) if c else np.nan
                    sbp_all = np.array([r["sbp"] for r in rows])
                    dbp_all = np.array([r["dbp"] for r in rows])
                    why = None
                    if np.isfinite(age) and age < args.min_age:
                        why = f"age {age:.0f}"
                    elif not np.isfinite(age) and payload["median_hr"] > NEONATE_HR \
                            and payload["median_sbp"] < NEONATE_SBP:
                        why = (f"probably a neonate (median HR {payload['median_hr']:.0f}, "
                               f"SBP {payload['median_sbp']:.0f})")
                    elif args.extremes_only and not (
                            np.any((sbp_all < 90) | (sbp_all >= 140))
                            or np.any((dbp_all < 50) | (dbp_all >= 90))):
                        why = "no extreme BP (--extremes-only)"
                    if why:
                        status[str(sid)] = {"status": "skip", "why": why}
                        print(f"  p{sid:06d}: skipped, {why}")
                        _save_json(status_path, status)
                        continue
                    # device features now, so the stored file is small
                    res = featurize_subject(payload, c)
                    out = {k: np.array([r[k] for r in rows], np.float32)
                           for k in ("t0_s", "sbp", "dbp", "map", "hr_abp", "sbp_sd", "n_beats")}
                    out.update({"ok": np.array([r[0] for r in res]),
                                "reason": np.array([r[1] for r in res]),
                                "S": np.array([r[2] for r in res], np.float32),
                                "T": np.array([r[3] for r in res], np.float32),
                                "Q": np.array([r[4] for r in res], np.float32)})
                    path = os.path.join(args.cache, "subjects", f"s_{sid:06d}.npz")
                    np.savez_compressed(path + ".tmp.npz", **out)
                    os.replace(path + ".tmp.npz", path)
                    split = "test" if is_test(sid, args.test_pct) else "train"
                    status[str(sid)] = {"status": "ok", "split": split, "windows": len(rows),
                                        "gate_ok": int(out["ok"].sum()),
                                        "first_record": first, "reasons": payload["reasons"]}
                    print(f"[{n_ok():5d} usable] p{sid:06d} {split:5s}: {len(rows):3d} windows, "
                          f"{int(out['ok'].sum()):3d} pass the device gate, median SBP "
                          f"{np.median(sbp_all):.0f}  ({payload['elapsed_s']:.0f} s)")
                else:
                    status[str(sid)] = {"status": st, "why": str(payload)[:300]
                                        if not isinstance(payload, dict) else payload.get("reason")}
                    if isinstance(payload, dict):
                        status[str(sid)]["reasons"] = payload.get("reasons", {})
                    print(f"  p{sid:06d}: {st} -- {str(payload if not isinstance(payload, dict) else payload.get('reason')).splitlines()[0][:90]}")
                _save_json(status_path, status)
        print(f"\n  done in {(time.time() - t0) / 60:.1f} min; {n_ok()} usable patients")
    bp_summary(args.cache)
    written = pack(args.cache, clin, args.out, args.part_mb, args)
    if written:
        print("\n  next: py -3 ppg_train.py vitaldb_features_part*.npz "
              f"{args.out}_part*.npz")


if __name__ == "__main__":
    main()
