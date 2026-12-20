#!/usr/bin/env python3
"""End-to-end test of the phone app (index.html) in headless Chromium.

A local copy of Pyodide stands in for the CDN, a fake Web Bluetooth device
replays readings made by the firmware's own code (device/test/host_test), and
the real laptop server (cloud/ppg_cloud_server.py) answers on 127.0.0.1.

usage: test_app.py SITE_URL PYODIDE_URL BLOB_DIR SERVER_DIR OUT_DIR
  SITE_URL     where index.html, phone_bridge.py and the core .py files are served
               (with test/ppg_phone_v1.html, the first app, for the migration check)
  BLOB_DIR     seg*.blob readings
  SERVER_DIR   holds ppg_bp_model.json and ppg_personal.json for the server
"""
import glob
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import zlib

import numpy as np
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "core"), os.path.join(ROOT, "phone")]
import phone_bridge as pb            # noqa: E402
import ppg_ble_receiver as rx        # noqa: E402

site, pyo, blob_dir, srv_dir, out = sys.argv[1:6]
os.makedirs(out, exist_ok=True)
URL = f"{site}/index.html?pyodide={pyo}"
PORT = 8765
STATUS, DATA, INFO = rx.STATUS_UUID, rx.DATA_UUID, rx.INFO_UUID
SEG = {int(os.path.basename(f)[3:-5]): open(f, "rb").read() for f in glob.glob(os.path.join(blob_dir, "seg*.blob"))}

MOCK = """
(() => {
  const chars = {};
  function mk(uuid) { const c = { uuid, value: null, _l: [],
      addEventListener(t, f) { this._l.push(f); },
      async startNotifications() { window.__notify.push(uuid); return this; },
      async readValue() { const v = window.__reads[uuid]; return new DataView(new Uint8Array(v || []).buffer); },
      async writeValueWithResponse(b) { const u = new Uint8Array(b.buffer, b.byteOffset, b.byteLength); window.__writes.push(Array.from(u)); } };
    c.writeValue = c.writeValueWithResponse; chars[uuid] = c; return c; }
  window.__writes = []; window.__reads = {}; window.__notify = [];
  window.__emit = (uuid, arr) => { const c = chars[uuid]; c.value = new DataView(new Uint8Array(arr).buffer); for (const f of c._l) f({ target: c }); };
  const device = { name: "PPG-BP-TEST", _l: [], addEventListener(t, f) { this._l.push(f); },
    gatt: { connected: false,
      async connect() { this.connected = true; return { async getPrimaryService() { return { async getCharacteristic(u) { return chars[u] || mk(u); } }; } }; },
      disconnect() { this.connected = false; device._l.forEach(f => f()); } } };
  Object.defineProperty(navigator, "bluetooth", { value: { async requestDevice(o) { window.__opts = o; return device; } } });
})();
"""

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")


def variant(seg, rid, t_start, reason=None, gap_ms=None):
    b = bytearray(SEG[seg])
    struct.pack_into("<I", b, 8, rid)
    struct.pack_into("<I", b, 12, int(t_start))
    if reason is not None:
        struct.pack_into("<B", b, 31, reason)
    if gap_ms is not None:                       # lost samples: flag, count, longest pause
        struct.pack_into("<H", b, 6, 1 << 8)
        struct.pack_into("<H", b, 86, 3)
        struct.pack_into("<H", b, 92, gap_ms)
    struct.pack_into("<I", b, len(b) - 4, zlib.crc32(bytes(b[:-4])) & 0xFFFFFFFF)
    return bytes(b)


def chunks(blob, rid, size=180):
    parts = [blob[i:i + size] for i in range(0, len(blob), size)]
    return [list(struct.pack("<HHH", rid & 0xFFFF, i, len(parts)) + p) for i, p in enumerate(parts)]


def idle(pg):
    for _ in range(3):
        pg.evaluate("() => window.__ppg.work()")
        time.sleep(0.05)


def wait_engine(pg, t=120):
    pg.wait_for_function("() => window.__ppg && window.__ppg.engine.state !== 'off' && window.__ppg.engine.state !== 'loading'",
                         timeout=t * 1000)
    return pg.evaluate("() => window.__ppg.engine.state")


def ingest(pg, blob):
    pg.evaluate("b => window.__ppg.ingestBlob(new Uint8Array(b))", list(blob))
    idle(pg)


status = bytearray(20)
struct.pack_into("<BBHBBHBBHIHB", status, 0, 0, 0, 95, 1, 1, 82750 // 4, 12, 70, 128, 1233, 0, 1)
info = json.dumps({"fw": "v3 rev3 test", "schedule": {"sleep_s": 120, "settle_min_s": 0,
                   "settle_max_s": 60, "read_s": 30}, "read_max_s": 30}).encode()

# ----------------------------------------------------------------- server
data_dir = os.path.join(out, "cloud_data")
shutil.rmtree(data_dir, ignore_errors=True)
srv = subprocess.Popen([sys.executable, os.path.join(ROOT, "cloud", "ppg_cloud_server.py"),
                        "--port", str(PORT), "--data", data_dir, "--quiet"],
                       cwd=srv_dir, stdout=open(os.path.join(out, "server.log"), "w"), stderr=subprocess.STDOUT)
time.sleep(1.5)
if srv.poll() is not None:
    sys.exit("the laptop server did not start (port %d in use?) -- see server.log" % PORT)
code = json.load(open(os.path.join(data_dir, "pairing.json")))["code"]
srv_model = os.path.join(srv_dir, "ppg_bp_model.json")
orig_model = open(srv_model).read()

now = time.time()
t_today = now - 25 * 60
lt = time.localtime(now - 86400)
t_yday = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 10, 0, 0, 0, 0, -1))
lt2 = time.localtime(now - 2 * 86400)
t_2days = time.mktime((lt2.tm_year, lt2.tm_mon, lt2.tm_mday, 9, 0, 0, 0, 0, -1))

try:
    with sync_playwright() as p:
        br = p.chromium.launch()

        # ===================================================== 1. migration
        print("\n1. Readings saved by the previous phone page are carried over")
        ctx = br.new_context(viewport={"width": 390, "height": 844})
        pg = ctx.new_page()
        pg.add_init_script(MOCK)
        pg.goto(f"{site}/test/ppg_phone_v1.html")
        pg.evaluate(f"() => {{ window.__reads['{INFO}'] = {list(info)}; window.__reads['{STATUS}'] = {list(status)}; }}")
        pg.click("#btnConnect")
        pg.wait_for_function("() => document.getElementById('conn').textContent.includes('PPG-BP-TEST')")
        old = variant(5, 7, t_today - 3600)
        for c in chunks(old, 7):
            pg.evaluate(f"a => window.__emit('{DATA}', a)", c)
        pg.wait_for_function("() => window.__ppg.app.readings.length === 1")
        pg.goto(URL)
        check("new app loads the analysis", wait_engine(pg) == "ready")
        idle(pg)
        m = pg.evaluate("() => window.__ppg.app.reads.map(r => [r.id, !!r.an, r.an && r.an.ok])")
        check("old reading migrated and analysed", m == [[7, True, True]], str(m))
        ctx.close()

        # ======================================================= 2. setup
        print("\n2. First run: profile, laptop, model")
        errors = []
        ctx = br.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, accept_downloads=True)
        pg = ctx.new_page()
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.add_init_script(MOCK)
        pg.goto(URL)
        check("analysis loads", wait_engine(pg) == "ready")
        pg.screenshot(path=os.path.join(out, "01_first_run.png"))
        pg.click("#tabBtnC")
        pg.fill("#pName", "Test User"); pg.fill("#pAge", "23"); pg.select_option("#pSex", "M")
        pg.fill("#pHeight", "175"); pg.fill("#pWeight", "70")
        pg.select_option("#pHtn", "1")                       # diagnosis questions (2.8)
        pg.click("#profileForm button[type=submit]")
        pg.wait_for_function("() => document.getElementById('profMsg').textContent === 'Saved.'")
        check("profile saved", pg.evaluate("() => window.__ppg.app.kv.profile.height_cm") == 175)
        check("diagnosis answers saved (htn yes, dm not sure)",
              pg.evaluate("() => [window.__ppg.app.kv.profile.htn, window.__ppg.app.kv.profile.dm]") == [1, None])
        pg.fill("#lapUrl", f"http://127.0.0.1:{PORT}")
        pg.fill("#lapCode", "000000")
        pg.click("#btnLap")
        pg.wait_for_function("() => !window.__ppg.app.lap.busy && ['code', 'ok', 'unreachable', 'http', 'error'].includes(window.__ppg.app.lap.state)")
        check("wrong pairing code is reported", pg.evaluate("() => window.__ppg.app.lap.state") == "code",
              pg.inner_text("#lapStatus")[:60])
        pg.fill("#lapCode", code)
        pg.click("#btnLap")
        pg.wait_for_function("() => window.__ppg.app.lap.state === 'ok' && window.__ppg.app.modelOffer && !window.__ppg.app.lap.busy")
        check("connects with the right code", True, pg.inner_text("#lapStatus"))
        check("offers the model (asks first)", pg.locator("#bannersC .banner").count() == 1 and
              "model" in pg.inner_text("#bannersC").lower() and not pg.evaluate("() => window.__ppg.engine.model"))
        pg.screenshot(path=os.path.join(out, "02_calibration_first.png"), full_page=True)
        pg.click("#bannersC button[data-b=model]")
        pg.wait_for_function("() => window.__ppg.engine.model && window.__ppg.app.kv.model_meta", timeout=60000)
        mm = pg.evaluate("() => window.__ppg.app.kv.model_meta")
        check("model downloaded and installed", mm["how"] == "accepted", f"version {mm['version']}")

        # =================================================== 3. readings
        print("\n3. Readings over Bluetooth -> BP on the phone")
        pg.click("#tabBtnR")
        pg.evaluate(f"() => {{ window.__reads['{INFO}'] = {list(info)}; window.__reads['{STATUS}'] = {list(status)}; }}")
        pg.click("#btnConnect")
        pg.wait_for_function("() => document.getElementById('conn').textContent.includes('PPG-BP-TEST')")
        b1 = variant(15, 201, t_today)
        for c in chunks(b1, 201):
            pg.evaluate(f"a => window.__emit('{DATA}', a)", c)
        pg.wait_for_function("() => window.__ppg.app.reads.length === 1 && window.__ppg.app.reads[0].est", timeout=60000)
        acked = [w for w in pg.evaluate("() => window.__writes") if w[0] == 4]
        check("reading acknowledged to the clip", acked and struct.unpack("<I", bytes(acked[-1][1:5]))[0] == 201)
        txt = pg.inner_text("#latest")
        check("latest card shows BP and pulse", "mmHg" in txt and "uncalibrated" in txt, txt.replace("\n", " ")[:90])

        # same reading in CPython, through the same bridge
        h = rx.decode_blob(b1)
        an_py = json.loads(pb.analyse(h["ir"].tolist(), h["red"].tolist(), h["fs_out"], h["clipped_ir"], 175))
        rec = pg.evaluate("() => { const r = window.__ppg.app.reads[0]; return { an: r.an, est: r.est, t: window.__ppg.m2000(r.t_s) }; }")
        fd = max(abs(rec["an"]["feats"][k] - v) / max(1e-9, abs(v)) for k, v in an_py["feats"].items()
                 if v is not None and rec["an"]["feats"].get(k) is not None)
        td = float(np.max(np.abs(np.array(rec["an"]["template"]) - np.array(an_py["template"]))))
        check("phone features = laptop features", fd < 1e-6 and td < 1e-6, f"max rel diff {fd:.1e}, template {td:.1e}")
        pb.load_model(orig_model)
        demo = {"age": 23, "sex": "M", "height_cm": 175, "weight_kg": 70, "htn": 1, "dm": None}
        py = json.loads(pb.predict(json.dumps([{"uid": "x", "t": rec["t"], "feats": an_py["feats"],
                                                 "template": an_py["template"]}]), json.dumps(demo), "[]"))[0]
        d = max(abs(rec["est"]["calfree"][t][0] - py["calfree"][t][0]) for t in ("sbp", "dbp", "map"))
        check("phone BP = laptop BP (calibration-free)", d < 0.01,
              f"phone {rec['est']['calfree']['sbp'][0]:.3f}/{rec['est']['calfree']['dbp'][0]:.3f}, "
              f"python {py['calfree']['sbp'][0]:.3f}/{py['calfree']['dbp'][0]:.3f}")
        check("processed waveform drawn", pg.evaluate("() => !!window.__ppg.app.reads[0].an.trace") and
              "beats found" in pg.inner_text("#pwInfo"), pg.inner_text("#pwInfo")[:60])

        # ================================================== 4. calibration
        print("\n4. Cuff reading against the latest reading, then a second reading")
        pg.click("#tabBtnC")
        pg.fill("#cSbp", "121"); pg.fill("#cDbp", "79"); pg.fill("#cCond", "at rest")
        pg.click("#btnCuff")
        idle(pg)
        check("cuff saved on the latest reading", pg.evaluate("() => window.__ppg.app.reads[0].cuff.sbp") == 121)
        check("cuff reading offered for sharing (not sent)", pg.evaluate(
            "() => window.__ppg.app.shares.filter(s => s.kind === 'cuff' && s.status === 'pending').length") == 1)
        ingest(pg, variant(35, 202, t_today + 150))
        e2 = pg.evaluate("() => window.__ppg.app.reads[0].est")
        check("next reading is calibrated on the cuff", e2["calibrated"] is not None and e2["n_cal"] == 1,
              f"{e2['calibrated']['sbp'][0]:.1f}/{e2['calibrated']['dbp'][0]:.1f}")
        e1 = pg.evaluate("() => window.__ppg.app.reads[1].est")
        check("the cuff reading itself is not calibrated on its own cuff", e1["n_cal"] == 0 and e1["calibrated"] is None)

        print("\n5. Import the laptop's calibration (ppg_personal.json)")
        pg.click("#btnImport")
        pg.wait_for_function("() => (window.__ppg.app.kv.laptop_anchors || []).length > 0")
        idle(pg)
        n_lap = pg.evaluate("() => window.__ppg.app.kv.laptop_anchors.length")
        e2 = pg.evaluate("() => window.__ppg.app.reads[0].est")
        check("estimates now use every cuff reading", e2["n_cal"] == n_lap + 1, f"{n_lap} imported, n_cal {e2['n_cal']}, method {e2['method']['sbp']}")
        # same prediction in CPython from the page's own inputs
        anc = pg.evaluate("() => window.__ppg.anchors()")
        items = pg.evaluate("() => window.__ppg.app.reads.filter(r => r.an && r.an.ok).map(r => ({uid: r.uid, t: window.__ppg.m2000(r.t_s), feats: r.an.feats, template: r.an.template, est: r.est}))")
        py = {o["uid"]: o for o in json.loads(pb.predict(json.dumps(items), json.dumps(demo), json.dumps(anc)))}
        d = max(abs(it["est"]["calibrated"][t][0] - py[it["uid"]]["calibrated"][t][0])
                for it in items for t in ("sbp", "dbp", "map"))
        check("phone calibrated BP = laptop (multi-reading)", d < 0.01, f"max diff {d:.2e} mmHg")
        pg.screenshot(path=os.path.join(out, "03_calibration.png"), full_page=True)

        # ================================================== 6. daily sets
        print("\n6. Daily sets: three readings in a row, picked at random once the day is over")
        for k, (seg, rid) in enumerate([(5, 101), (50, 102), (65, 103), (80, 104), (15, 105)]):
            ingest(pg, variant(seg, rid, t_yday + k * 150))
        for k, rid in enumerate([50, 52, 53]):          # not three in a row
            ingest(pg, variant(35, rid, t_2days + k * 300))
        idle(pg)
        sh = pg.evaluate("() => window.__ppg.app.shares.filter(s => s.kind === 'daily')")
        yd = [s for s in sh if s["status"] == "pending"]
        nd = [s for s in sh if s["day"] != yd[0]["day"]] if yd else sh
        ids = yd[0]["ids"] if yd else []
        check("yesterday: one set of 3 consecutive readings", len(yd) == 1 and ids == list(range(ids[0], ids[0] + 3))
              and 101 <= ids[0] <= 103, str(ids))
        check("day without 3 in a row: nothing picked", len(nd) == 0)
        if not yd:
            print("    DEBUG reads", pg.evaluate("() => window.__ppg.app.reads.map(r => [r.id, new Date(r.t_s*1000).toISOString(), !!r.an, r.an && r.an.ok, !!r.est])"))
            print("    DEBUG shares", pg.evaluate("() => window.__ppg.app.shares.map(s => [s.sid, s.status])"))
            print("    DEBUG log", pg.inner_text("#log")[:1500])
            print("    DEBUG engine", pg.inner_text("#engine"))
        check("asks before sharing (banner + badge)", "ready to share" in pg.inner_text("#bannersC") and
              pg.inner_text("#badge").strip() != "")
        pg.click("#tabBtnR")
        pg.screenshot(path=os.path.join(out, "04_readings_banner.png"))
        pg.click("#bannersR button[data-b=share]")
        pg.wait_for_function("() => !window.__ppg.app.sending && window.__ppg.app.shares.every(s => s.status !== 'pending')", timeout=20000)
        recs = [json.loads(l) for l in open(os.path.join(data_dir, "shared_readings.jsonl"))]
        kinds = sorted(r["kind"] for r in recs)
        check("laptop received the set and the cuff reading", kinds == ["cuff", "daily", "daily", "daily"], str(kinds))
        bad = [k for r in recs for k in r if k in ("ir", "red", "raw", "trace", "wave", "waveform")]
        check("no waveform in what was shared", not bad and all(len(r["template"]) == 128 for r in recs) and
              all(len(r["feats"]) >= 25 for r in recs), f"{len(recs[0]['feats'])} features + 128-point beat each")
        cuffrec = [r for r in recs if r["kind"] == "cuff"][0]
        check("cuff record carries the cuff value and profile", cuffrec["cuff"]["sbp"] == 121 and
              cuffrec["profile"]["height_cm"] == 175 and cuffrec["user"] == "Test User")

        print("\n7. Automatic sharing")
        pg.click("#tabBtnC")
        pg.check("#autoShare")
        ingest(pg, variant(50, 203, t_today + 300))
        pg.evaluate("() => { const r = window.__ppg.app.reads[0]; return r; }")
        pg.fill("#cSbp", "128"); pg.fill("#cDbp", "83")
        pg.click("#btnCuff")
        idle(pg)
        pg.wait_for_function("() => !window.__ppg.app.sending && !window.__ppg.app.shares.some(s => s.status === 'pending')", timeout=20000)
        recs = [json.loads(l) for l in open(os.path.join(data_dir, "shared_readings.jsonl"))]
        check("new cuff reading shared without asking", len(recs) == 5 and recs[-1]["cuff"]["sbp"] == 128)

        # ================================================== 8. model updates
        print("\n8. Model updates: ask first; install by itself after 3 months")
        m = json.loads(orig_model); m["created"] = "2026-12-01T10:00:00"
        open(srv_model, "w").write(json.dumps(m))
        pg.evaluate("() => window.__ppg.lapCheck(true)")
        pg.wait_for_function("() => window.__ppg.app.modelOffer && !window.__ppg.app.lap.busy")
        check("newer model offered, not installed", "newer model" in pg.inner_text("#bannersC").lower() and
              pg.evaluate("() => window.__ppg.app.kv.model_meta.version") == mm["version"])
        pg.click("#bannersC button[data-b=hideModel]")
        check("'Not now' keeps the current model", pg.locator("#bannersC .banner").count() == 0 and
              pg.evaluate("() => window.__ppg.app.kv.model_meta.version") == mm["version"])
        pg.screenshot(path=os.path.join(out, "05_model_declined.png"), full_page=True)
        pg.evaluate("async () => { const m = window.__ppg.app.kv.model_meta; m.installed_at = Date.now() - 91 * 86400e3; await window.__ppg.kvSet('model_meta', m); }")
        pg.evaluate("() => window.__ppg.lapCheck(false)")
        pg.wait_for_function("() => window.__ppg.app.kv.model_meta.how.startsWith('automatic')", timeout=60000)
        mm2 = pg.evaluate("() => window.__ppg.app.kv.model_meta")
        check("after 3 months the newest model installs by itself", mm2["version"] != mm["version"], f"{mm['version']} -> {mm2['version']}")
        idle(pg)
        check("estimates redone with the new model", pg.evaluate(
            "() => window.__ppg.app.reads.filter(r => r.est).every(r => r.est.key.startsWith(window.__ppg.app.kv.model_meta.version))"))

        # ================================================ 9. bad reading, storage, chart
        print("\n9. A rejected reading, waveform storage, chart")
        ingest(pg, variant(65, 204, t_today + 450, reason=7))
        pg.click("#tabBtnR")
        txt = pg.inner_text("#latest")
        check("rejected reading explained, last good BP still shown", "not used" in txt and "Motion" in txt and "mmHg" in txt)
        ingest(pg, variant(80, 205, t_today + 600, reason=2, gap_ms=230))
        txt = pg.inner_text("#latest")
        check("lost samples: the clip's longest pause is shown", "230 ms" in txt and "80 ms" in txt, txt.split("not used")[-1][:110].replace("\n", " "))
        raw = pg.evaluate("() => window.__ppg.app.reads.filter(r => r.raw).map(r => r.id).sort((a,b)=>a-b)")
        check("waveform kept only for the last good, latest and cuff readings", raw == [201, 203, 205], str(raw))
        trace = pg.evaluate("() => window.__ppg.app.reads.filter(r => r.an && r.an.trace).map(r => r.id)")
        check("processed waveform kept for the last good reading only", trace == [203], str(trace))
        pg.click("#rangeChips button[data-r='3d']")
        pg.locator("#trend").scroll_into_view_if_needed()
        box = pg.locator("#trend").bounding_box()
        px = pg.evaluate("() => { const h = window.__ppg.app.trendHit; return h.X(h.pts[h.pts.length - 1].t); }")
        pg.mouse.move(box["x"] + px - 40, box["y"] + box["height"] / 2)
        pg.mouse.move(box["x"] + px, box["y"] + box["height"] / 2)
        check("chart tooltip on hover", pg.is_visible("#tip") and "mmHg" in pg.inner_text("#tip"), pg.inner_text("#tip").replace("\n", " ")[:60])
        pg.locator("#trend").scroll_into_view_if_needed()
        pg.screenshot(path=os.path.join(out, "06_readings_light.png"), full_page=True)
        pg.mouse.move(0, 0)
        pg.click("#rangeChips button[data-r='custom']")
        pg.wait_for_selector("#cFrom", state="visible", timeout=5000)
        check("custom range offers from/to", pg.is_visible("#cFrom") and pg.is_visible("#cTo"))
        pg.click("#rangeChips button[data-r='1w']")
        pg.wait_for_selector("#cFrom", state="hidden", timeout=5000)
        check("from/to hidden for the preset ranges", not pg.is_visible("#cFrom"))
        pg.click("#rangeChips button[data-r='1d']")
        with pg.expect_download() as dl:
            pg.click("#latest button[data-a=save]")
        path = os.path.join(out, dl.value.suggested_filename); dl.value.save_as(path)
        check("last good reading saves as a capture file", open(path).read().startswith("# ppg_phone.html capture"), os.path.basename(path))

        print("\n10. Reload: everything persists; readings analysed by an older rule are redone")
        n_before = pg.evaluate("() => window.__ppg.app.reads.length")
        old_uid = pg.evaluate("""async () => { const r = window.__ppg.app.reads.find(x => x.raw && x.cuff);
            r.an.sp = 'p3-integer-predecimation-steady-start'; await window.__ppg.DB.put('reads', r); return r.uid; }""")
        pg.reload(); wait_engine(pg); idle(pg)
        sp = pg.evaluate("u => { const r = window.__ppg.app.reads.find(x => x.uid === u); return [r.an.sp, !!r.est]; }", old_uid)
        check("an old-rule reading with its waveform kept is re-analysed", sp[0] == pg.evaluate("() => window.__ppg.engine.ver.signal_path") and sp[1], str(sp))
        check("readings, estimates and model survive a reload",
              pg.evaluate("() => window.__ppg.app.reads.length") == n_before and pg.evaluate("() => window.__ppg.engine.model")
              and "mmHg" in pg.inner_text("#latest"))
        check("no page errors", not errors, "; ".join(errors[:3]))
        pg.screenshot(path=os.path.join(out, "07_readings_top.png"))
        ctx.close()

        # =========================================================== 11. dark
        print("\n11. Dark mode")
        ctx = br.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, color_scheme="dark")
        pg = ctx.new_page()
        pg.add_init_script(MOCK)
        pg.goto(URL); wait_engine(pg)
        # copy the state over through the test hooks: same flow, quicker
        pg.evaluate("async p => { await window.__ppg.kvSet('profile', p); }", {"name": "Test User", "age": 23, "sex": "M", "height_cm": 175, "weight_kg": 70, "htn": 1, "dm": None})
        pg.evaluate("async c => { await window.__ppg.kvSet('laptop', c); await window.__ppg.lapCheck(true); }", {"url": f"http://127.0.0.1:{PORT}", "code": code})
        pg.click("#tabBtnC"); pg.click("#bannersC button[data-b=model]")
        pg.wait_for_function("() => window.__ppg.engine.model", timeout=60000)
        for k, (seg, rid) in enumerate([(5, 301), (15, 302), (35, 303), (50, 304), (65, 305), (80, 306)]):
            ingest(pg, variant(seg, rid, t_yday + 8 * 3600 + k * 1800))
        ingest(pg, variant(15, 310, t_today))
        pg.fill("#cSbp", "118"); pg.fill("#cDbp", "77"); pg.click("#btnCuff"); idle(pg)
        ingest(pg, variant(35, 311, t_today + 150))
        pg.click("#tabBtnR"); pg.click("#rangeChips button[data-r='3d']")
        pg.screenshot(path=os.path.join(out, "08_readings_dark.png"), full_page=True)
        pg.click("#tabBtnC")
        pg.screenshot(path=os.path.join(out, "09_calibration_dark.png"), full_page=True)
        ctx.close()
        br.close()
finally:
    open(srv_model, "w").write(orig_model)
    srv.terminate()

print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
