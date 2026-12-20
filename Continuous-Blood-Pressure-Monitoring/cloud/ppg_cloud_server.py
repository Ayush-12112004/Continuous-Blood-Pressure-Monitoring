#!/usr/bin/env python3
"""
ppg_cloud_server.py -- the "cloud" for the phone app, running on your laptop.

The phone is the Wi-Fi hotspot, the laptop joins it, and this server answers
the phone app (index.html, opened from GitHub Pages) over that local network.
Nothing leaves the hotspot: no internet service is involved.

  * sends the trained model (ppg_bp_model.json) when the app asks for it
  * sends your cuff calibration (ppg_personal.json), if you import it
  * receives the readings you agree to share: features only, never a
    waveform (the server refuses anything that looks like one)

Run it in the folder that holds ppg_bp_model.json:

    py -3 ppg_cloud_server.py

It prints the address and the pairing code to type into the app once
(Calibration tab -> Laptop). Standard library only.

Shared readings land in cloud_data/:
    shared_readings.jsonl   everything received, one record per line
    shared_readings.csv     the same as a table (no beat shapes)
"""

import argparse
import gzip
import hashlib
import hmac
import json
import os
import re
import secrets
import socket
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

VERSION = "ppg_cloud_server 1.1 2026-11-30"
PORT = 8765
MAX_BODY = 8 * 1024 * 1024
# Not needed to estimate BP on the phone; dropped from the download.
MODEL_DROP = ("cv_metrics", "test_metrics", "learning_curve")
# A shared record must not carry any of these: the phone keeps the waveform.
WAVE_KEYS = {"ir", "red", "raw", "wave", "waveform", "trace", "samples", "signal"}
CSV_FIELDS = ["received_at", "user", "uid", "kind", "rev", "set_day", "recorded_at",
              "cuff_sbp", "cuff_dbp", "est_sbp", "est_dbp", "est_map", "est_kind",
              "hr_bpm", "consistency", "beats_kept", "harmonics", "artifact_pct",
              "clip_pi_pct", "clip_hr_bpm", "model_created", "feature_version",
              "signal_path"]

LOCK = threading.Lock()


# ------------------------------------------------------------------ helpers
def lan_addresses():
    """This laptop's IPv4 addresses, the hotspot one first."""
    found = []
    try:                                   # the interface with the default route
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        found.append(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.append(info[4][0])
    except OSError:
        pass
    out = []
    for a in found:
        if a not in out and not a.startswith("127."):
            out.append(a)
    private = [a for a in out if re.match(r"^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)", a)]
    return private + [a for a in out if a not in private]


def file_version(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:12]


def contains_wave(obj, depth=0):
    """True if a record carries something waveform-like."""
    if depth > 6:
        return False
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in WAVE_KEYS:
                return True
            if contains_wave(v, depth + 1):
                return True
    elif isinstance(obj, list):
        if len(obj) > 512:                  # a beat template is 128 numbers
            return True
        return any(contains_wave(v, depth + 1) for v in obj[:600])
    return False


def csv_cell(v):
    if v is None:
        return ""
    s = str(v)
    if any(c in s for c in ',"\n'):
        s = '"' + s.replace('"', '""') + '"'
    return s


# ------------------------------------------------------------------- server
class Store:
    def __init__(self, folder, model_path, personal_path, code):
        self.folder = folder
        self.model_path = model_path
        self.personal_path = personal_path
        self.code = code
        self.jsonl = os.path.join(folder, "shared_readings.jsonl")
        self.csv = os.path.join(folder, "shared_readings.csv")
        self.seen = set()
        if os.path.exists(self.jsonl):
            with open(self.jsonl, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                        self.seen.add((r.get("user", ""), r.get("uid", ""), r.get("kind", ""),
                                       str(r.get("rev", 0))))
                    except ValueError:
                        pass

    def model_info(self):
        if not os.path.exists(self.model_path):
            return None
        with open(self.model_path, encoding="utf-8") as fh:
            m = json.load(fh)
        return {"version": file_version(self.model_path), "created": m.get("created"),
                "feature_version": m.get("feature_version"), "script": m.get("script"),
                "objective": m.get("objective"), "file": os.path.basename(self.model_path)}

    def model_body(self):
        with open(self.model_path, encoding="utf-8") as fh:
            m = json.load(fh)
        for k in MODEL_DROP:
            m.pop(k, None)
        return json.dumps(m, separators=(",", ":")).encode("utf-8")

    def save_shared(self, payload):
        user = payload.get("user") or {}
        name = str(user.get("name") or "").strip() or "unnamed"
        recs = payload.get("records") or []
        if not isinstance(recs, list) or not recs:
            raise ValueError("no records")
        if contains_wave(recs):
            raise PermissionError("records contain a waveform; only features are accepted")
        now = datetime.now().isoformat(timespec="seconds")
        new, dup = [], 0
        with LOCK:
            for r in recs:
                if not isinstance(r, dict) or not r.get("uid"):
                    continue
                key = (name, str(r["uid"]), str(r.get("kind", "")), str(r.get("rev", 0)))
                if key in self.seen:
                    dup += 1
                    continue
                self.seen.add(key)
                rec = dict(r)
                rec.update({"received_at": now, "user": name,
                            "profile": {k: user.get(k) for k in
                                        ("age", "sex", "height_cm", "weight_kg", "htn", "dm")}})
                new.append(rec)
            if new:
                os.makedirs(self.folder, exist_ok=True)
                with open(self.jsonl, "a", encoding="utf-8") as fh:
                    for rec in new:
                        fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                self._append_csv(new)
        return len(new), dup

    def _append_csv(self, recs):
        feat_names = sorted({k for r in recs for k in (r.get("feats") or {})})
        header_needed = not os.path.exists(self.csv)
        if not header_needed:
            with open(self.csv, encoding="utf-8") as fh:
                cols = fh.readline().strip().split(",")
            extra = [k for k in feat_names if "f_" + k not in cols]
            if extra:       # new feature columns: start a fresh table, keep the old one
                os.replace(self.csv, self.csv.replace(".csv", f"_{datetime.now():%Y%m%d_%H%M%S}.csv"))
                header_needed = True
            else:
                feat_names = [c[2:] for c in cols if c.startswith("f_")]
        with open(self.csv, "a", encoding="utf-8", newline="") as fh:
            if header_needed:
                fh.write(",".join(CSV_FIELDS + ["f_" + k for k in feat_names]) + "\n")
            for r in recs:
                est = r.get("estimate") or {}
                q = r.get("quality") or {}
                clip = r.get("clip") or {}
                cuff = r.get("cuff") or {}
                model = r.get("model") or {}
                row = {"received_at": r["received_at"], "user": r["user"], "uid": r["uid"],
                       "kind": r.get("kind"), "rev": r.get("rev", 0),
                       "set_day": r.get("set_day"),
                       "recorded_at": r.get("recorded_at"),
                       "cuff_sbp": cuff.get("sbp"), "cuff_dbp": cuff.get("dbp"),
                       "est_sbp": est.get("sbp"), "est_dbp": est.get("dbp"),
                       "est_map": est.get("map"), "est_kind": est.get("kind"),
                       "hr_bpm": q.get("hr_bpm"), "consistency": q.get("consistency"),
                       "beats_kept": q.get("beats_kept"), "harmonics": q.get("harmonics"),
                       "artifact_pct": q.get("artifact_pct"),
                       "clip_pi_pct": clip.get("pi_pct"), "clip_hr_bpm": clip.get("hr_bpm"),
                       "model_created": model.get("created"),
                       "feature_version": r.get("feature_version"),
                       "signal_path": r.get("signal_path")}
                feats = r.get("feats") or {}
                fh.write(",".join([csv_cell(row[c]) for c in CSV_FIELDS] +
                                  [csv_cell(feats.get(k)) for k in feat_names]) + "\n")


def origin_allowed(origin, extra):
    if not origin:
        return False
    if origin in extra:
        return True
    u = urlparse(origin)
    host = u.hostname or ""
    if u.scheme == "https" and host.endswith(".github.io"):
        return True
    if u.scheme in ("http", "https") and host in ("localhost", "127.0.0.1"):
        return True
    return False


def make_handler(store, extra_origins, quiet):
    class Handler(BaseHTTPRequestHandler):
        server_version = "ppg-cloud/1.0"

        def log_message(self, fmt, *args):
            if not quiet:
                sys.stdout.write(f"  {datetime.now():%H:%M:%S}  {self.address_string()}  "
                                 f"{fmt % args}\n")

        # -- plumbing
        def _cors(self):
            origin = self.headers.get("Origin")
            if origin_allowed(origin, extra_origins):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, X-PPG-Code")
                self.send_header("Access-Control-Expose-Headers", "X-Model-Version, X-Raw-Length")
                self.send_header("Access-Control-Allow-Private-Network", "true")
                self.send_header("Access-Control-Max-Age", "600")

        def _send(self, code, body, ctype="application/json", headers=None, compress=False):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode("utf-8")
            elif isinstance(body, str):
                body = body.encode("utf-8")
            headers = dict(headers or {})
            if compress and "gzip" in (self.headers.get("Accept-Encoding") or ""):
                headers["X-Raw-Length"] = str(len(body))       # lets the app show a percentage
                body = gzip.compress(body, 6)                    # the model: 6.4 MB -> about 2.4 MB
                headers["Content-Encoding"] = "gzip"
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _authed(self):
            got = (self.headers.get("X-PPG-Code") or "").strip()
            return bool(got) and hmac.compare_digest(got, store.code)

        def _deny(self):
            self._send(401, {"error": "wrong or missing pairing code"})

        # -- routes
        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                return self._send(200, "<!doctype html><meta charset=utf-8><title>PPG laptop</title>"
                                       "<p>PPG laptop server is running. Open the phone app and "
                                       "enter this address and the pairing code.</p>", "text/html")
            if path == "/api/hello":
                info = store.model_info()
                return self._send(200, {"app": "ppg-cloud", "server": VERSION,
                                        "paired": self._authed(),
                                        "model": bool(info),
                                        "personal": os.path.exists(store.personal_path)})
            if not self._authed():
                return self._deny()
            if path == "/api/model/info":
                info = store.model_info()
                return self._send(200, info) if info else \
                    self._send(404, {"error": f"no {os.path.basename(store.model_path)} here"})
            if path == "/api/model":
                info = store.model_info()
                if not info:
                    return self._send(404, {"error": "no model file"})
                return self._send(200, store.model_body(),
                                  headers={"X-Model-Version": info["version"]}, compress=True)
            if path == "/api/personal":
                if not os.path.exists(store.personal_path):
                    return self._send(404, {"error": "no ppg_personal.json here"})
                with open(store.personal_path, encoding="utf-8") as fh:
                    return self._send(200, fh.read(), compress=True)
            return self._send(404, {"error": "unknown path"})

        def do_POST(self):
            path = urlparse(self.path).path
            if not self._authed():
                return self._deny()
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._send(413, {"error": "body missing or too large"})
            try:
                payload = json.loads(self.rfile.read(n).decode("utf-8"))
            except ValueError:
                return self._send(400, {"error": "not JSON"})
            if path == "/api/share":
                try:
                    saved, dup = store.save_shared(payload)
                except PermissionError as e:
                    return self._send(422, {"error": str(e)})
                except ValueError as e:
                    return self._send(400, {"error": str(e)})
                print(f"  {datetime.now():%H:%M:%S}  received {saved} new reading(s)"
                      + (f", {dup} already here" if dup else ""))
                return self._send(200, {"saved": saved, "already_had": dup})
            return self._send(404, {"error": "unknown path"})

    return Handler


def load_code(folder, new):
    path = os.path.join(folder, "pairing.json")
    if not new and os.path.exists(path):
        try:
            with open(path) as fh:
                c = json.load(fh).get("code", "")
            if re.fullmatch(r"\d{6}", c):
                return c
        except ValueError:
            pass
    code = f"{secrets.randbelow(10**6):06d}"
    os.makedirs(folder, exist_ok=True)
    with open(path, "w") as fh:
        json.dump({"code": code, "created": datetime.now().isoformat(timespec="seconds")}, fh)
    return code


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="The phone app's laptop server (hotspot only).")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--model", default=None, help="model file (default: ppg_bp_model.json "
                    "in the current folder, else beside this script)")
    ap.add_argument("--personal", default=None, help="calibration file to offer for import "
                    "(default: ppg_personal.json beside the model)")
    ap.add_argument("--data", default="cloud_data", help="where shared readings are saved")
    ap.add_argument("--allow-origin", action="append", default=[],
                    help="extra page origin allowed to connect (GitHub Pages and localhost "
                         "are always allowed)")
    ap.add_argument("--new-code", action="store_true", help="make a new pairing code")
    ap.add_argument("--quiet", action="store_true", help="do not log every request")
    a = ap.parse_args()

    model = a.model or next((p for p in ("ppg_bp_model.json",
                                         os.path.join(here, "ppg_bp_model.json"))
                             if os.path.exists(p)), "ppg_bp_model.json")
    personal = a.personal or os.path.join(os.path.dirname(os.path.abspath(model)),
                                          "ppg_personal.json")
    code = load_code(a.data, a.new_code)
    store = Store(a.data, os.path.abspath(model), os.path.abspath(personal), code)
    info = store.model_info()

    srv = ThreadingHTTPServer(("0.0.0.0", a.port), make_handler(store, set(a.allow_origin), a.quiet))
    addrs = lan_addresses()
    print(f"\n  {VERSION}")
    print(f"  model:     {model}" + (f"  (version {info['version']}, made {info['created']})"
                                     if info else "  -- NOT FOUND: the app cannot download one"))
    print(f"  personal:  {personal}" + ("" if os.path.exists(personal) else "  (none)"))
    print(f"  saving to: {os.path.abspath(a.data)}")
    print("\n  In the app (Calibration tab -> Laptop) enter:")
    if addrs:
        print(f"      address   http://{addrs[0]}:{a.port}")
        for x in addrs[1:]:
            print(f"                (or http://{x}:{a.port})")
    else:
        print(f"      address   http://<this laptop's IP>:{a.port}   (ipconfig shows it)")
    print(f"      code      {code}")
    print("\n  The phone must be the hotspot this laptop is connected to.")
    print("  Windows asks once whether Python may accept connections: allow it,")
    print("  including on public networks (a phone hotspot usually counts as public).")
    print("  Ctrl+C stops the server.\n")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopped")


if __name__ == "__main__":
    main()
