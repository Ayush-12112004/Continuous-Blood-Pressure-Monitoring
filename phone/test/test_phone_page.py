#!/usr/bin/env python3
"""Drive ppg_phone.html in Chromium with a fake Web Bluetooth device that
replays a blob made by the firmware's own code (device/test/host_test), and
check the page decodes, acknowledges, stores and exports it exactly like the
Python receiver."""
import os, sys, struct, json
import numpy as np
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.abspath(os.path.join(HERE, "..", "ppg_phone.html"))
sys.path.insert(0, os.path.join(HERE, ".."))
import ppg_ble_receiver as rx

blob_path, out_dir = sys.argv[1], sys.argv[2]
blob = open(blob_path, "rb").read()
MOCK = """
(() => {
  const chars = {};
  function mk(uuid) { const c = { uuid, value: null, _l: [],
      addEventListener(t, f) { this._l.push(f); },
      async startNotifications() { window.__notify.push(uuid); return this; },
      async readValue() { const v = window.__reads[uuid]; return new DataView(new Uint8Array(v || []).buffer); },
      async writeValueWithResponse(b) { const u = b instanceof DataView ? new Uint8Array(b.buffer, b.byteOffset, b.byteLength) : new Uint8Array(b.buffer, b.byteOffset, b.byteLength); window.__writes.push(Array.from(u)); } };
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
STATUS, DATA, INFO = rx.STATUS_UUID, rx.DATA_UUID, rx.INFO_UUID
ok = True
def check(name, cond, detail=""):
    global ok; ok &= bool(cond); print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")

status = bytearray(20)
struct.pack_into("<BBHBBHBBHIHB", status, 0, 0, 0, 95, 1, 1, 82750 // 4, 12, 70, 128, 1233, 0, 1)
info = json.dumps({"fw": "v3 rev1 test", "schedule": {"sleep_s": 120, "settle_min_s": 15, "settle_max_s": 60, "read_s": 30}, "read_max_s": 30}).encode()

with sync_playwright() as p:
    b = p.chromium.launch()
    for scheme in ("light", "dark"):
        ctx = b.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2,
                            color_scheme=scheme, accept_downloads=True)
        pg = ctx.new_page()
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.add_init_script(MOCK)
        pg.goto("file://" + PAGE)
        pg.evaluate(f"() => {{ window.__reads['{INFO}'] = {list(info)}; window.__reads['{STATUS}'] = {list(status)}; }}")
        pg.click("#btnConnect")
        pg.wait_for_function("() => document.getElementById('conn').textContent.includes('PPG-BP-TEST')")
        writes = pg.evaluate("() => window.__writes")
        if scheme == "light":
            check("connects, subscribes, sends the time", writes and writes[0][0] == 3 and
                  len(pg.evaluate("() => window.__notify")) == 2, f"first write {writes[:1]}")
            check("status shown", "Next reading in 1:3" in pg.inner_text("#stateSub"), pg.inner_text("#stateSub"))
        # a corrupted copy first: must be rejected, not stored, not acknowledged
        bad = bytearray(blob); bad[500] ^= 0xFF
        def send(data, rid):
            payload = 238
            total = (len(data) + payload - 1) // payload
            for i in range(total):
                ch = struct.pack("<HHH", rid & 0xFFFF, i, total) + bytes(data[i * payload:(i + 1) * payload])
                pg.evaluate(f"() => window.__emit('{DATA}', {list(ch)})")
        send(bad, 1234)
        pg.wait_for_timeout(200)
        if scheme == "light":
            check("corrupted reading rejected", pg.locator(".reading").count() == 0 and
                  "CRC mismatch" in pg.text_content("#log"))
        send(blob, 1234)
        pg.wait_for_function("() => document.querySelectorAll('.reading').length === 1")
        acks = [w for w in pg.evaluate("() => window.__writes") if w[0] == 4]
        if scheme == "light":
            check("good reading stored and acknowledged", acks and struct.unpack("<I", bytes(acks[-1][1:5]))[0] == 1234,
                  pg.inner_text(".reading .m"))
            with pg.expect_download() as d:
                pg.click('.reading [data-a="save"]')
            path = os.path.join(out_dir, d.value.suggested_filename)
            d.value.save_as(path)
            r = rx.decode_blob(blob)
            js = np.loadtxt(path, delimiter=",", comments="#", skiprows=0, usecols=(2, 3), dtype=float,
                            converters=None, ndmin=2, encoding=None) if False else None
            import pandas as pd
            dfj = pd.read_csv(path, comment="#")
            dmax = max(np.abs(dfj["red"].to_numpy() - r["red"]).max(), np.abs(dfj["ir"].to_numpy() - r["ir"]).max())
            check("saved file == Python decoder", len(dfj) == r["n"] and dmax < 0.0011, f"{len(dfj)} rows, max diff {dmax:.4f}")
            hdr = {ln.split(":")[0][2:]: ln.split(":", 1)[1].strip() for ln in open(path) if ln.startswith("# ") and ":" in ln}
            check("header carries what ppg_calib needs", hdr.get("measured_fs_hz") == f"{r['fs_out']:.4f}" and
                  hdr.get("settle_discarded_s") == str(r["settle_s"]) and hdr.get("device_clipped") == "0", "")
            # reload: the reading survives (IndexedDB)
            pg.reload(); pg.wait_for_function("() => document.querySelectorAll('.reading').length === 1")
            check("reading survives a page reload", True)
            # recording state text
            st2 = bytearray(status); st2[0] = 2; struct.pack_into("<H", st2, 2, 22)
        pg.click("#btnConnect") if pg.is_visible("#btnConnect") else None
        pg.wait_for_timeout(300)
        pg.screenshot(path=os.path.join(out_dir, f"phone_{scheme}.png"), full_page=True)
        check(f"no script errors ({scheme})", not errors, "; ".join(errors))
        ctx.close()
    b.close()
print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
