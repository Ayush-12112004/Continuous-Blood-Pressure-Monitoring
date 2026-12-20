#!/usr/bin/env python3
"""
run_pipeline.py -- the whole overnight job in one command.

    double-click run_pipeline.bat        (or: py -3 run_pipeline.py)

Stages (each one resumes if the pipeline is stopped and started again):

  1. setup       check Python, install/upgrade the packages
  2. first look  download + process the first 200 held-out test patients
  3. check       sanity-check what came out (usable fraction, quality-gate
                 pass rate, BP label ranges); stops only if something is
                 fundamentally broken, since the kept waveforms let any
                 feature problem be fixed later without downloading again
  4. download    everything else, in batches of 200; network failures are
                 retried with growing waits
  5. train       ppg_train.py on all the features -> ppg_bp_model.json and
                 train_report/
  6. summary     the list of files to attach, in pipeline_summary.txt

The PC is kept awake while this runs (the screen may still turn off).
Everything printed is also written to pipeline_logs/.

AUTO-FIX WITH CLAUDE CODE (optional, on by default if `claude` is found)

If a stage crashes with a code error (not a network error), the pipeline
asks Claude Code, non-interactively, to fix it, then retries the stage.
Guard rails, because nobody is watching:
  * at most 2 fix attempts per stage
  * Claude may edit only vitaldb_fetch.py (download stages) or ppg_train.py
    (training). ppg_calib.py and ppg_model.py compute the features -- if
    they changed halfway through, early and late batches would not match --
    so they are locked: any change to them is undone and the stage stops
  * Claude may read files and run Python syntax checks, nothing else: no
    downloads, no installs, no deleting data
  * every script is backed up first (pipeline_backups/) and every change is
    written to the log as a diff, so it can be reviewed or undone
  * if the fixed script no longer compiles, the backup is restored
Turn it off with --no-auto-fix.
"""

import argparse
import datetime as dt
import difflib
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = ["vitaldb_fetch.py", "ppg_calib.py", "ppg_model.py", "ppg_train.py"]


def spath(name):
    """Where a script lives: this folder, or ../core when the project is laid
    out by segment (ppg_calib.py and ppg_model.py are shared with the phone)."""
    here = os.path.join(HERE, name)
    core = os.path.join(HERE, "..", "core", name)
    return here if os.path.exists(here) or not os.path.exists(core) else os.path.abspath(core)
LOCKED = ["ppg_calib.py", "ppg_model.py"]
PACKAGES = ["vitaldb", "numpy", "scipy", "pandas", "scikit-learn", "matplotlib"]
IMPORT_NAMES = {"scikit-learn": "sklearn"}
STATE = os.path.join(HERE, "pipeline_state.json")
LOG_DIR = os.path.join(HERE, "pipeline_logs")
VERSION = "run_pipeline 1.0 2026-11-29"

NETWORK_PATTERNS = [
    "URLError", "ConnectionError", "ConnectionResetError", "ConnectionAbortedError",
    "RemoteDisconnected", "IncompleteRead", "TimeoutError", "timed out",
    "HTTPError", "getaddrinfo failed", "Temporary failure in name resolution",
    "SSLError", "ProtocolError", "Max retries exceeded", "No route to host",
    "Network is unreachable", "EOFError", "BadGzipFile", "zlib.error",
]
DISK_PATTERNS = ["No space left on device", "Errno 28", "WinError 112",
                 "There is not enough space on the disk"]


# ============================================================ logging
class Log:
    def __init__(self):
        os.makedirs(LOG_DIR, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(LOG_DIR, f"pipeline_{stamp}.log")
        self.fh = open(self.path, "a", encoding="utf-8", errors="replace")

    def __call__(self, msg=""):
        line = f"[{dt.datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()

    def raw(self, text):
        sys.stdout.write(text)
        sys.stdout.flush()
        self.fh.write(text)
        self.fh.flush()


LOG = None


def banner(title):
    LOG("")
    LOG("=" * 70)
    LOG(title)
    LOG("=" * 70)


# ============================================================ keep awake
def keep_awake(on=True):
    """Stop Windows from sleeping while this process runs (the display may
    still switch off). No effect on other systems."""
    if os.name != "nt":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception as e:
        LOG(f"(could not ask Windows to stay awake: {e} -- set Power & sleep "
            f"to 'Never' while this runs)")


# ============================================================ state
def load_state():
    if os.path.exists(STATE):
        with open(STATE) as fh:
            return json.load(fh)
    return {"done": [], "fix_attempts": {}, "fixes": []}


def save_state(st):
    tmp = STATE + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(st, fh, indent=1)
    os.replace(tmp, STATE)


# ============================================================ running things
def run(cmd, tail_lines=300):
    """Run a command, stream its output to screen + log, return (code, tail)."""
    LOG("$ " + " ".join(cmd))
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    tail = []
    try:
        p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             env=env, text=True,
                             encoding="utf-8", errors="replace", bufsize=1)
    except FileNotFoundError as e:
        return 127, [str(e)]
    for line in p.stdout:
        LOG.raw(line)
        tail.append(line)
        if len(tail) > tail_lines:
            tail.pop(0)
    p.wait()
    return p.returncode, tail


def classify(tail):
    text = "".join(tail)
    if any(s in text for s in DISK_PATTERNS):
        return "disk"
    if "MemoryError" in text:
        return "memory"
    if "Traceback" in text:
        # the LAST exception decides: a network error deep in a traceback
        last = text[text.rfind("Traceback"):]
        if any(s in last for s in NETWORK_PATTERNS):
            return "network"
        return "code"
    if any(s in text for s in NETWORK_PATTERNS):
        return "network"
    return "unknown"


def py():
    return [sys.executable]


# ============================================================ auto-fix
FIX_RULES = """\
# Automatic fix request from run_pipeline.py

Nobody is awake to answer questions. A stage of an overnight data pipeline
crashed. Your job is to make the failing command run again WITHOUT changing
what the science computes.

## The failure
Stage: {stage}
Command: {command}
Error class (guessed by the pipeline): {klass}

Last lines of output:
```
{tail}
```

## Rules -- follow all of them
1. You may edit ONLY these files: {editable}
   Everything else is read-only. In particular ppg_calib.py and ppg_model.py
   compute the features; changing them would make early and late batches
   inconsistent. Any change to them is automatically undone.
2. Do NOT change: quality-gate thresholds, BP labelling rules, how the
   held-out test patients are chosen, evaluation metrics, model choice, or
   feature definitions. Fix the crash, nothing more. Prefer the smallest
   change that works (e.g. a guard for an empty array, a type conversion,
   a version-compatibility fallback).
3. Do NOT run the download or the training yourself, do not install
   packages, do not delete, move or rewrite any data file (*.npz, *.json,
   *.csv, the vitaldb_cache folder). The pipeline re-runs the stage itself.
4. You may read any file here and check syntax with
   `py -3 -m py_compile <file>` or `python -m py_compile <file>`.
5. If this is not a code bug (network or server outage, disk full, missing
   package, corrupted download), change nothing.
6. Finish by writing pipeline_fix_result.md with: what the cause was, what
   you changed (file, function, why), or NO_CODE_FIX and the reason.
"""


def file_hash(p):
    if not os.path.exists(p):
        return None
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def try_autofix(args, st, stage, command, tail, klass, editable):
    if args.no_auto_fix:
        return False
    claude = args.claude_cmd or shutil.which("claude")
    if not claude:
        # the native Windows installer's location, in case PATH was not updated
        for c in (os.path.expanduser(r"~\.local\bin\claude.exe"),
                  os.path.expanduser("~/.local/bin/claude")):
            if os.path.exists(c):
                claude = c
                break
    if not claude:
        LOG("auto-fix: Claude Code CLI ('claude') not found on PATH -- skipping. "
            "Install it (see the instructions) or run with --no-auto-fix.")
        return False
    n = st["fix_attempts"].get(stage, 0)
    if n >= 2:
        LOG(f"auto-fix: already tried twice for '{stage}' -- not trying again")
        return False
    st["fix_attempts"][stage] = n + 1
    save_state(st)

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    bdir = os.path.join(HERE, "pipeline_backups", f"{stamp}_{stage}")
    os.makedirs(bdir, exist_ok=True)
    before = {}
    for s in SCRIPTS:
        src = spath(s)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(bdir, s))
            before[s] = file_hash(src)

    req = os.path.join(HERE, "pipeline_fix_request.md")
    with open(req, "w", encoding="utf-8") as fh:
        fh.write(FIX_RULES.format(stage=stage, command=" ".join(command), klass=klass,
                                  tail="".join(tail[-150:]),
                                  editable=", ".join(editable)))
    res = os.path.join(HERE, "pipeline_fix_result.md")
    if os.path.exists(res):
        os.remove(res)

    # Edit rules also cover creating files (Write); "./" = this folder only.
    allowed = ",".join(["Read", "Grep", "Glob"] +
                       [f"Edit(./{e})" for e in editable + ["pipeline_fix_result.md"]] +
                       ["Bash(py -3 -m py_compile *)", "Bash(python -m py_compile *)",
                        # native Windows without Git for Windows uses PowerShell
                        "PowerShell(py -3 -m py_compile *)",
                        "PowerShell(python -m py_compile *)"])
    cmd = [claude, "-p",
           "Read pipeline_fix_request.md in this folder and follow it exactly.",
           "--permission-mode", "default",
           "--allowedTools", allowed,
           "--max-turns", "30"]
    banner(f"AUTO-FIX attempt {n+1}/2 for stage '{stage}' (Claude Code)")
    LOG(f"backup of all scripts: {bdir}")
    try:
        p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True,
                           stdin=subprocess.DEVNULL,
                           encoding="utf-8", errors="replace", timeout=1800)
        LOG.raw((p.stdout or "") + (p.stderr or "") + "\n")
        LOG(f"Claude Code exited with code {p.returncode}")
    except subprocess.TimeoutExpired:
        LOG("Claude Code took longer than 30 minutes -- stopped")
    except Exception as e:
        LOG(f"could not run Claude Code: {e}")

    # ---- guard rails
    changed, restored = [], False
    for s in SCRIPTS:
        now = file_hash(spath(s))
        if now != before.get(s):
            changed.append(s)
    bad = [s for s in changed if s not in editable]
    if bad:
        LOG(f"auto-fix touched locked file(s) {bad} -- restoring ALL scripts from backup")
        restored = True
    else:
        for s in changed:
            r = subprocess.run(py() + ["-m", "py_compile", spath(s)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                LOG(f"{s} no longer compiles after the fix -- restoring backup\n{r.stderr}")
                restored = True
                continue
            # A crash fix is small. A big deletion (or an emptied file, which
            # still "compiles" and "runs") is not a fix -- undo it.
            with open(os.path.join(bdir, s), encoding="utf-8", errors="replace") as fh:
                a = fh.readlines()
            with open(spath(s), encoding="utf-8", errors="replace") as fh:
                b = fh.readlines()
            removed = sum(1 for l in difflib.ndiff(a, b) if l.startswith("- "))
            if removed > 40 or len(b) < 0.9 * len(a):
                LOG(f"{s}: the 'fix' removes {removed} lines ({len(a)} -> {len(b)}) -- "
                    f"too large to trust unattended; restoring backup")
                restored = True
    if restored:
        for s in SCRIPTS:
            b = os.path.join(bdir, s)
            if os.path.exists(b):
                shutil.copy2(b, spath(s))
        changed = []

    for s in changed:
        with open(os.path.join(bdir, s), encoding="utf-8", errors="replace") as fh:
            a = fh.readlines()
        with open(spath(s), encoding="utf-8", errors="replace") as fh:
            b = fh.readlines()
        LOG(f"--- change made by Claude Code to {s} ---")
        LOG.raw("".join(difflib.unified_diff(a, b, f"backup/{s}", s)) + "\n")

    summary = ""
    if os.path.exists(res):
        with open(res, encoding="utf-8", errors="replace") as fh:
            summary = fh.read()
        LOG("Claude Code's explanation:")
        LOG.raw(summary + "\n")
    st["fixes"].append({"time": stamp, "stage": stage, "changed": changed,
                        "restored": restored, "backup": bdir,
                        "explanation": summary[:2000]})
    save_state(st)
    if not changed:
        LOG("auto-fix made no usable change")
        return False
    return True


# ============================================================ script versions
# Text that only the current version of each script contains. Browsers save
# a second download of the same file as "name (1).py", leaving the OLD copy
# under the real name -- which is the one Python would import.
MARKERS = {
    "vitaldb_fetch.py": ['SCRIPT_VERSION = "vitaldb_fetch 2.', "--disk-gb", "--refeaturize",
                         "api.vitaldb.net/cases"],
    "ppg_calib.py": ["def signal_features(", "def quality_gate(", "def cmd_predict_ml(",
                     "predict_multi("],
    "ppg_model.py": ['FEATURE_VERSION = "f2"', "class MLP:", "def nn_raw_inputs(",
                     '"delta_dz"', "def detect_events(", "def _stacked(", "def combine_anchors("],
    "ppg_train.py": ['SCRIPT_VERSION = "ppg_train 2.', "def train_nn(", "def finetune(",
                     "def attach_demographics(", "def detector_experiments(",
                     "def stacker_experiment(", "def multi_calibration_study("],
}


def _is_current(path, name):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return False
    return all(m in text for m in MARKERS[name])


def check_scripts():
    ok = True
    for name in SCRIPTS:
        path = spath(name)
        folder = os.path.dirname(path)
        stem, ext = os.path.splitext(name)
        # other copies the browser may have made: "name (1).py", "name(2).py"
        others = [f for f in os.listdir(folder)
                  if re.fullmatch(re.escape(stem) + r"\s?\(\d+\)" + re.escape(ext), f)]
        good_other = [f for f in others if _is_current(os.path.join(folder, f), name)]
        if os.path.exists(path) and _is_current(path, name):
            continue
        ok = False
        if not os.path.exists(path):
            msg = f"{name} is missing from this folder."
        else:
            msg = f"{name} here is an OLDER version."
        if good_other:
            msg += (f" The current version is saved as '{good_other[0]}': delete the old "
                    f"one (if any) and rename that file to exactly {name}.")
        else:
            msg += f" Download the latest {name} into this folder (named exactly {name})."
        LOG("  " + msg)
    if ok:
        LOG("all four scripts are present and up to date")
    return ok


# ============================================================ stages
def stage_setup(args):
    banner("1/6  setup")
    LOG(f"{VERSION}   Python {sys.version.split()[0]}   folder {HERE}")
    if sys.version_info < (3, 10):
        LOG("Python 3.10 or newer is needed (vitaldb requires it). Install it from "
            "python.org and run again.")
        return False
    if not check_scripts():
        return False
    need = []
    for p in PACKAGES:
        try:
            __import__(IMPORT_NAMES.get(p, p))
        except ImportError:
            need.append(p)
    if need or args.upgrade:
        code, _ = run(py() + ["-m", "pip", "install", "-U"] + (PACKAGES if args.upgrade else need))
        if code != 0:
            LOG("package installation failed -- check the internet connection")
            return False
    _, _, free = shutil.disk_usage(HERE)
    cache = 0
    for root, _, files in os.walk(os.path.join(HERE, "vitaldb_cache")):
        for f in files:
            try:
                cache += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    # what the cache may grow to: free space + what it already holds, minus
    # room for the output files and logs
    room = (free + cache) / 1e9 - 0.3
    if room < args.disk_gb:
        if room < 0.5:
            LOG(f"only {free/1e9:.1f} GB free -- need at least ~1 GB. Free some space.")
            return False
        LOG(f"only {free/1e9:.1f} GB free: lowering the disk budget from "
            f"{args.disk_gb:.1f} to {room:.1f} GB")
        args.disk_gb = round(room, 2)
    LOG(f"free disk space here: {free/1e9:.1f} GB; the download will keep itself "
        f"under {args.disk_gb:.1f} GB (plus ~0.1 GB of output files)")
    return True


def fetch(args, st, stage, extra):
    """Run vitaldb_fetch.py until it completes, with retries."""
    base = py() + [os.path.join(HERE, "vitaldb_fetch.py"),
                   "--disk-gb", str(args.disk_gb), "--workers", str(args.workers)]
    if args.fetch_args:
        base += args.fetch_args.split()
    waits = [60, 300, 900, 1800, 1800, 3600]     # for crashes (server down...)
    workers_cut = False
    attempt = 0
    rounds = 0                                   # for a few cases that failed
    while True:
        cmd = base + extra
        code, tail = run(cmd)
        status_path = os.path.join(HERE, "vitaldb_cache", "status.json")
        n_err = 0
        if os.path.exists(status_path):
            with open(status_path) as fh:
                stt = json.load(fh)
            n_err = sum(1 for v in stt.values() if v.get("status") == "error")
        if code == 0 and n_err == 0:
            if glob.glob(os.path.join(HERE, "vitaldb_features_part*.npz")):
                return True
            LOG("the download step finished but produced no feature files")
            code, tail = 1, tail + ["RuntimeError: vitaldb_fetch.py exited 0 without "
                                    "writing vitaldb_features_part*.npz\n"]
        if code == 0:
            # finished, but some cases failed to download: a few more rounds
            rounds += 1
            if rounds > 3:
                LOG(f"{n_err} cases still fail after 3 extra rounds -- continuing "
                    f"without them")
                return True
            LOG(f"{n_err} cases failed to download; round {rounds}/3 to retry them "
                f"in 2 min")
            time.sleep(120)
            continue
        klass = classify(tail)
        if klass == "disk":
            LOG("disk full -- stopping. Free some space and run again (it resumes).")
            return False
        if klass == "memory" and not workers_cut:
            LOG("out of memory -- retrying with one download at a time")
            base = [a for a in base]
            i = base.index("--workers")
            base[i + 1] = "1"
            workers_cut = True
            continue
        if klass == "code":
            if try_autofix(args, st, stage, cmd, tail, klass, ["vitaldb_fetch.py"]):
                continue
            LOG("stopping: a code error that could not be fixed automatically")
            return False
        if attempt >= len(waits):
            LOG("still failing after repeated retries -- stopping (run again later; "
                "it resumes)")
            return False
        w = waits[attempt]
        attempt += 1
        LOG(f"({klass}) waiting {w//60} min before trying again "
            f"(retry {attempt}/{len(waits)})")
        time.sleep(w)


def check(args):
    banner("3/6  check the first batch")
    import numpy as np
    parts = sorted(glob.glob(os.path.join(HERE, "vitaldb_features_part*.npz")))
    status_path = os.path.join(HERE, "vitaldb_cache", "status.json")
    if not parts or not os.path.exists(status_path):
        LOG("no feature files were produced -- something is wrong")
        return False
    with open(status_path) as fh:
        stt = json.load(fh)
    tried = sum(1 for v in stt.values() if v["status"] in ("ok", "skip"))
    usable = sum(1 for v in stt.values() if v["status"] == "ok")
    ok, sbp, dbp, n = [], [], [], 0
    reasons = {}
    for p in parts:
        d = np.load(p, allow_pickle=False)
        ok.append(d["ok"])
        sbp.append(d["sbp"])
        dbp.append(d["dbp"])
        for r in d["reason"]:
            reasons[str(r)] = reasons.get(str(r), 0) + 1
    ok, sbp, dbp = np.concatenate(ok), np.concatenate(sbp), np.concatenate(dbp)
    gate = float(ok.mean()) if len(ok) else 0.0
    lines = [
        f"cases tried {tried}, usable {usable} ({100*usable/max(1,tried):.0f} %)",
        f"windows {len(ok)}, {len(ok)/max(1,usable):.1f} per usable case",
        f"device quality gate passed {100*gate:.0f} % of windows",
        f"arterial-line labels: SBP median {np.median(sbp):.0f} "
        f"(5-95 % {np.percentile(sbp,5):.0f}-{np.percentile(sbp,95):.0f}), "
        f"DBP median {np.median(dbp):.0f} "
        f"(5-95 % {np.percentile(dbp,5):.0f}-{np.percentile(dbp,95):.0f}) mmHg",
        "window outcomes: " + ", ".join(f"{k} {v}" for k, v in
                                        sorted(reasons.items(), key=lambda kv: -kv[1])),
    ]
    for l in lines:
        LOG("  " + l)
    with open(os.path.join(HERE, "pipeline_check.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    fatal = []
    if usable < 0.10 * max(1, tried):
        fatal.append("fewer than 10 % of cases were usable")
    if len(ok) < 5 * max(1, usable):
        fatal.append("fewer than 5 windows per usable case")
    if not (85 <= np.median(sbp) <= 160 and 40 <= np.median(dbp) <= 95):
        fatal.append("BP labels are outside any plausible range")
    if fatal:
        LOG("STOPPING before the big download: " + "; ".join(fatal) +
            ". Attach pipeline_check.txt and the log so this can be looked at.")
        return False
    if gate < 0.30:
        LOG(f"NOTE: only {100*gate:.0f} % of windows pass the device quality gate. "
            f"Continuing anyway -- the waveforms are kept, so the features can be "
            f"recomputed later (--refeaturize) without downloading again.")
    else:
        LOG("looks sane -- continuing with the full download")
    return True


def train(args, st):
    banner("5/6  train")
    parts = sorted(glob.glob(os.path.join(HERE, "vitaldb_features_part*.npz")))
    # MIMIC-III ICU patients, if mimic_fetch.py has been run (README 8f)
    parts += sorted(glob.glob(os.path.join(HERE, "mimic_features_part*.npz")))
    out = os.path.join(HERE, "ppg_bp_model.json")
    if (not args.retrain and os.path.exists(out) and parts and
            os.path.getmtime(out) > max(os.path.getmtime(p) for p in parts)):
        LOG("model is newer than the features -- skipping (use --retrain to redo)")
        return True
    cmd = py() + [os.path.join(HERE, "ppg_train.py")] + parts + [
        "--out", out, "--report-dir", os.path.join(HERE, "train_report")]
    if args.train_args:
        cmd += args.train_args.split()
    while True:
        t_start = time.time()
        code, tail = run(cmd)
        if code == 0:
            if os.path.exists(out) and os.path.getmtime(out) >= t_start - 1:
                return True
            LOG("training reported success but wrote no model file -- treating as a failure")
            tail = tail + ["RuntimeError: ppg_train.py exited 0 without writing the model\n"]
            klass = "code"
        else:
            klass = classify(tail)
        if klass == "memory" and "--workers" not in cmd:
            LOG("out of memory -- retrying with one worker")
            cmd += ["--workers", "1"]
            continue
        if klass in ("code", "unknown") and try_autofix(args, st, "train", cmd, tail,
                                                        klass, ["ppg_train.py"]):
            continue
        LOG("training failed -- the downloaded features are safe; attach them and "
            "the log and the training can be run elsewhere")
        return False


def summary(args, st, ok_all):
    banner("6/6  summary")
    files = (sorted(glob.glob(os.path.join(HERE, "vitaldb_features_part*.npz"))) +
             sorted(glob.glob(os.path.join(HERE, "vitaldb_qa_waves_part*.npz"))))
    rep = os.path.join(HERE, "train_report")
    extra = [os.path.join(HERE, "ppg_bp_model.json"), os.path.join(rep, "report.md")] + \
        sorted(glob.glob(os.path.join(rep, "*.png"))) + \
        [os.path.join(HERE, "pipeline_check.txt"), LOG.path]
    files += [f for f in extra if os.path.exists(f)]
    lines = ["Pipeline " + ("FINISHED" if ok_all else "STOPPED EARLY -- see the log"),
             "", "Attach these files:"] + [f"  {f}" for f in files]
    if st["fixes"]:
        lines += ["", f"Claude Code made {len(st['fixes'])} fix attempt(s); the diffs "
                      f"are in the log and backups in pipeline_backups/."]
    for l in lines:
        LOG(l)
    with open(os.path.join(HERE, "pipeline_summary.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


# ============================================================ main
def main():
    global LOG
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--disk-gb", type=float, default=3.8,
                    help="most disk the download may use (default 3.8, which "
                         "with outputs and logs stays within 4 GB)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--first-look", type=int, default=200,
                    help="patients in the first-look run (default 200)")
    ap.add_argument("--no-train", action="store_true", help="download only")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--upgrade", action="store_true", help="upgrade all packages")
    ap.add_argument("--no-auto-fix", action="store_true",
                    help="never call Claude Code")
    ap.add_argument("--fetch-args", default="", help=argparse.SUPPRESS)
    ap.add_argument("--train-args", default="", help=argparse.SUPPRESS)
    ap.add_argument("--claude-cmd", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    LOG = Log()
    keep_awake(True)
    st = load_state()
    ok_all = False
    try:
        if not stage_setup(args):
            return 1
        if "first_look" not in st["done"]:
            banner(f"2/6  first look: {args.first_look} held-out test patients")
            if not fetch(args, st, "first_look", ["--cases", str(args.first_look)]):
                return 1
            st["done"].append("first_look")
            save_state(st)
        if "check" not in st["done"]:
            if not check(args):
                return 1
            st["done"].append("check")
            save_state(st)
        if "download" not in st["done"]:
            banner("4/6  full download (batches of 200; resumes if interrupted)")
            if not fetch(args, st, "download", []):
                return 1
            st["done"].append("download")
            save_state(st)
        if not args.no_train:
            if not train(args, st):
                return 1
        ok_all = True
        return 0
    except KeyboardInterrupt:
        LOG("stopped by you -- run again to resume")
        return 1
    finally:
        try:
            summary(args, st, ok_all)
        except Exception as e:
            LOG(f"(could not write summary: {e})")
        keep_awake(False)


if __name__ == "__main__":
    sys.exit(main())
