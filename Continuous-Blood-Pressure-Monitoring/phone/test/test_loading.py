#!/usr/bin/env python3
"""How the phone app starts when things go wrong, in headless Chromium.

  1. a .py file missing next to index.html -> reported at once, Try again works
  2. cdn.jsdelivr.net blocked -> Python comes from the next CDN host
  3. the model downloaded while Python is still loading -> saved, then loaded
     when Python is ready; download progress is shown

The CDN hosts are intercepted and served from a local Pyodide copy.

usage: test_loading.py SITE_DIR PYODIDE_DIR SERVER_DIR OUT_DIR
  SITE_DIR  folder with index.html, phone_bridge.py, ppg_model.py, ppg_calib.py
"""
import json
import mimetypes
import os
import shutil
import subprocess
import sys
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
site_dir, pyo_dir, srv_dir, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
SITE_PORT, LAP_PORT = 8011, 8766
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")


# a private copy of the site, so files can be removed and restored
site = os.path.join(out, "site")
shutil.rmtree(site, ignore_errors=True)
shutil.copytree(site_dir, site, symlinks=True)
httpd = ThreadingHTTPServer(("127.0.0.1", SITE_PORT), partial(SimpleHTTPRequestHandler, directory=site))
SimpleHTTPRequestHandler.log_message = lambda *a: None
threading.Thread(target=httpd.serve_forever, daemon=True).start()
URL = f"http://localhost:{SITE_PORT}/index.html"

data_dir = os.path.join(out, "cloud_data")
shutil.rmtree(data_dir, ignore_errors=True)
srv = subprocess.Popen([sys.executable, os.path.join(ROOT, "cloud", "ppg_cloud_server.py"), "--port", str(LAP_PORT),
                        "--data", data_dir, "--quiet"], cwd=srv_dir, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
time.sleep(1.5)
if srv.poll() is not None:
    sys.exit("laptop server did not start")
code = json.load(open(os.path.join(data_dir, "pairing.json")))["code"]

DELAY = {"s": 0.0}
hits = {}


def serve_cdn(route):
    """Serve https://<host>/pyodide/v314.0.7/full/<file> from the local copy."""
    url = route.request.url
    host = url.split("/")[2]
    hits[host] = hits.get(host, 0) + 1
    if host == "cdn.jsdelivr.net":
        return route.abort("connectionrefused")          # as if the network blocks it
    name = url.split("/full/", 1)[1].split("?")[0]
    path = os.path.join(pyo_dir, name)
    if not os.path.exists(path):
        return route.fulfill(status=404, body="not found")
    if DELAY["s"] and name.endswith(".whl"):
        time.sleep(DELAY["s"])
    ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
    if name.endswith(".mjs"):
        ctype = "text/javascript"
    route.fulfill(status=200, body=open(path, "rb").read(), content_type=ctype,
                  headers={"Access-Control-Allow-Origin": "*"})


try:
    with sync_playwright() as p:
        br = p.chromium.launch()

        print("\n1. A .py file missing on the site")
        os.rename(os.path.join(site, "ppg_calib.py"), os.path.join(site, "ppg_calib.py.away"))
        ctx = br.new_context(viewport={"width": 390, "height": 844})
        for h in ("cdn.jsdelivr.net", "fastly.jsdelivr.net", "gcore.jsdelivr.net"):
            ctx.route(f"https://{h}/**", serve_cdn)
        pg = ctx.new_page()
        t = time.time()
        pg.goto(URL)
        pg.wait_for_function("() => window.__ppg.engine.state === 'error'", timeout=30000)
        txt = pg.inner_text("#bannersR")
        check("reported within seconds, before downloading Python", time.time() - t < 10 and not hits,
              f"{time.time() - t:.1f} s, CDN requests {sum(hits.values())}")
        check("the message names the missing file", "ppg_calib.py is missing" in txt, txt.replace("\n", " ")[:110])
        check("header points to the message", "see the message below" in pg.inner_text("#engine"))
        pg.screenshot(path=os.path.join(out, "L1_missing_file.png"))
        os.rename(os.path.join(site, "ppg_calib.py.away"), os.path.join(site, "ppg_calib.py"))

        print("\n2. Try again, with cdn.jsdelivr.net blocked")
        pg.click("#bannersR button[data-b=retry]")
        pg.wait_for_function("() => window.__ppg.engine.state !== 'loading'", timeout=180000)
        check("Python loads from the next host", pg.evaluate("() => window.__ppg.engine.state") == "ready" and
              hits.get("fastly.jsdelivr.net", 0) > 3, str(hits))
        check("the failure on the first host is logged", "cdn.jsdelivr.net failed" in pg.evaluate("() => document.getElementById('log').textContent"))
        check("error banner gone", pg.locator("#bannersR .banner").count() == 0)
        ctx.close()

        print("\n3. The model downloaded while Python is still loading")
        hits.clear()
        DELAY["s"] = 6.0                                    # slow network for the big packages
        ctx = br.new_context(viewport={"width": 390, "height": 844})
        for h in ("cdn.jsdelivr.net", "fastly.jsdelivr.net", "gcore.jsdelivr.net"):
            ctx.route(f"https://{h}/**", serve_cdn)
        pg = ctx.new_page()
        pg.goto(URL + "#calibration")
        pg.wait_for_function("() => window.__ppg.engine.state === 'loading'")
        pg.evaluate("async c => { await window.__ppg.kvSet('laptop', c); await window.__ppg.lapCheck(true); }",
                    {"url": f"http://127.0.0.1:{LAP_PORT}", "code": code})
        check("model offered while Python is loading", pg.evaluate("() => !!window.__ppg.app.modelOffer") and
              pg.evaluate("() => window.__ppg.engine.state") == "loading")
        head = pg.inner_text("#engine")
        check("header shows the loading step and elapsed time", "Downloading" in head and head.rstrip().endswith("s"), head)
        seen = []
        pg.expose_function("__seen", lambda m: seen.append(m))
        pg.evaluate("""() => { const el = document.getElementById('lapStatus');
            new MutationObserver(() => window.__seen(el.textContent)).observe(el, { childList: true, characterData: true, subtree: true }); }""")
        pg.click("#bannersC button[data-b=model]")
        pg.wait_for_function("() => window.__ppg.app.kv.model_meta && /saved|installed/i.test(document.getElementById('lapStatus').textContent)", timeout=60000)
        st = pg.inner_text("#lapStatus")
        check("saved without waiting for Python", pg.evaluate("() => window.__ppg.engine.state") == "loading" and
              "saved on the phone" in st, st)
        check("download progress shown", any("Downloading the model" in m for m in seen), " | ".join(dict.fromkeys(seen))[:150])
        pg.screenshot(path=os.path.join(out, "L3_saved_while_loading.png"))
        pg.wait_for_function("() => window.__ppg.engine.state === 'ready'", timeout=240000)
        check("model loaded once Python is ready", pg.evaluate("() => window.__ppg.engine.model") and
              pg.inner_text("#engine") == "Analysis ready", pg.inner_text("#engine"))
        mm = pg.evaluate("() => window.__ppg.app.kv.model_meta")
        check("model details recorded", mm["created"] == "2026-11-29T21:25:15" and mm["version"], f"{mm['version']} made {mm['created']}")
        ctx.close()
        br.close()
finally:
    srv.terminate()
    httpd.shutdown()

print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
