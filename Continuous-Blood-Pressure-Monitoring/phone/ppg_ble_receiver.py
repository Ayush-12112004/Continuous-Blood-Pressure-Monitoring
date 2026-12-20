#!/usr/bin/env python3
"""
ppg_ble_receiver.py -- the phone's job, on a laptop: receive readings from
the clip over Bluetooth, check them, save them, and (optionally) run the
model on each one as it arrives.

    py -3 -m pip install bleak numpy scipy pandas
    py -3 ppg_ble_receiver.py                     # find the clip, receive, save
    py -3 ppg_ble_receiver.py --predict           # ... and estimate BP for each reading
    py -3 ppg_ble_receiver.py --sleep 120 --warmup 10 --read 20    # change the schedule

It is the reference for the phone app (ppg_phone.html): same protocol, same
checks, same file format. Readings are written as captures in the recorder's
CSV format (sample,t_s,red,ir with a '# key: value' header), so everything
in ppg_calib.py works on them unchanged: predict-ml, personalize, the
database.

While it runs, type a command and press Enter:
    m             measure now
    c 128/82      the cuff reading taken DURING the last reading: written into
                  its file header, which makes it a calibration/test capture
    p / r         pause / resume the schedule
    s             device status
    q             quit

Protocol: device/ppg_ble_node/protocol.h (this file mirrors its numbers).
"""

import argparse
import asyncio
import os
import struct
import subprocess
import sys
import threading
import time
import zlib
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "core"))   # shared code, if laid out by segment

# ---------------------------------------------------------------- protocol --
SERVICE_UUID = "8f1d0001-6b7e-4c1a-9e55-2a4c3b9d7e10"
STATUS_UUID = "8f1d0002-6b7e-4c1a-9e55-2a4c3b9d7e10"
DATA_UUID = "8f1d0003-6b7e-4c1a-9e55-2a4c3b9d7e10"
CONTROL_UUID = "8f1d0004-6b7e-4c1a-9e55-2a4c3b9d7e10"
INFO_UUID = "8f1d0005-6b7e-4c1a-9e55-2a4c3b9d7e10"
MAGIC, FORMAT_VERSION, HEADER_LEN, CHUNK_HDR = 0x31475050, 1, 96, 6

CMD = {"measure": 0x01, "schedule": 0x02, "time": 0x03, "ack": 0x04, "resend": 0x05,
       "pause": 0x06, "resume": 0x07, "clear": 0x08, "identify": 0x09}
STATES = ["idle (sensor asleep)", "warm-up (not used) - keep still", "RECORDING - keep still", "processing",
          "paused", "no sensor"]
FLAGS = ["no_finger", "clipped", "too_dark", "drift", "weak_pulse", "no_rhythm",
         "artifact", "not_settled", "fifo_lost"]
# plain language, as the app shows it (same keys as ppg_model.REJECT_TEXT where they overlap)
REASON_TEXT = {
    0: "Good reading.",
    1: "No finger detected -- slide the finger fully into the clip.",
    2: "Samples were lost on the device -- this reading cannot be used.",
    3: "Sensor saturated -- LED too bright or ambient light leaking.",
    4: "Too little light returned -- press the finger gently onto the sensor.",
    5: "The contact never settled before the reading -- keep the hand relaxed and still.",
    6: "Signal still settling -- wait for the contact to stabilise.",
    7: "Motion artefact -- keep still for the whole reading.",
    8: "No regular pulse found -- keep the hand still and relaxed.",
    9: "Pulse too weak -- warm the hand, press gently, shield from light.",
    10: "Sensor saturated even at the lowest LED current -- shield it from ambient light.",
    11: "The sensor is not answering -- check its wiring.",
}

# header layout: (name, struct code, offset) -- protocol.h 'Off'
HEADER_FIELDS = [
    ("magic", "I", 0), ("version", "B", 4), ("header_len", "B", 5), ("flags", "H", 6),
    ("id", "I", 8), ("t_start", "I", 12), ("age_s", "I", 16), ("fs_out", "f", 20),
    ("fs_raw", "f", 24), ("n", "H", 28), ("n_ch", "B", 30), ("reason", "B", 31),
    ("red_scale", "f", 32), ("red_offset", "f", 36), ("ir_scale", "f", 40),
    ("ir_offset", "f", 44), ("dc_red", "f", 48), ("dc_ir", "f", 52), ("pi_ir", "f", 56),
    ("hr_bpm", "f", 60), ("periodicity", "f", 64), ("drift_pct_min", "f", 68),
    ("artifact_pct", "f", 72), ("clipped_ir", "H", 76), ("clipped_red", "H", 78),
    ("led_red", "B", 80), ("led_ir", "B", 81), ("settle_s", "H", 82), ("batt_mv", "H", 84),
    ("fifo_overflows", "H", 86), ("uptime_s", "I", 88), ("max_gap_ms", "H", 92),
    ("repaired", "H", 94),
]


class BlobError(ValueError):
    pass


def decode_blob(blob, received_at=None):
    """One reading's bytes -> dict with the header fields and the two
    channels as float arrays (dequantised: q * scale + offset)."""
    b = bytes(blob)
    if len(b) < HEADER_LEN + 4:
        raise BlobError(f"too short ({len(b)} bytes)")
    h = {k: struct.unpack_from("<" + c, b, o)[0] for k, c, o in HEADER_FIELDS}
    if h["magic"] != MAGIC:
        raise BlobError("not a reading (bad magic)")
    if h["version"] != FORMAT_VERSION or h["header_len"] != HEADER_LEN:
        raise BlobError(f"format {h['version']}/{h['header_len']} -- update this receiver")
    n = h["n"]
    if len(b) != HEADER_LEN + 4 * n + 4:
        raise BlobError(f"length {len(b)} != {HEADER_LEN + 4 * n + 4}")
    crc = struct.unpack_from("<I", b, len(b) - 4)[0]
    if zlib.crc32(b[:-4]) & 0xFFFFFFFF != crc:
        raise BlobError("CRC mismatch")
    q = np.frombuffer(b, dtype="<i2", count=2 * n, offset=HEADER_LEN).astype(np.float64)
    h["red"] = q[:n] * np.float32(h["red_scale"]) + np.float32(h["red_offset"])
    h["ir"] = q[n:] * np.float32(h["ir_scale"]) + np.float32(h["ir_offset"])
    h["flag_names"] = [name for i, name in enumerate(FLAGS) if h["flags"] & (1 << i)]
    h["reason_text"] = REASON_TEXT.get(h["reason"], f"reason {h['reason']}")
    now = received_at or time.time()
    h["started_at"] = (h["t_start"] if h["t_start"] else now - h["age_s"])
    return h


class Reassembler:
    """DATA notifications -> complete blobs. Chunks of one reading arrive in
    order on a BLE link; a missing or repeated chunk just restarts it, and the
    device resends anything not acknowledged."""

    def __init__(self):
        self.rid = None
        self.parts = []
        self.total = 0

    def feed(self, chunk):
        if len(chunk) < CHUNK_HDR:
            return None
        rid, idx, total = struct.unpack_from("<HHH", chunk, 0)
        if idx == 0:
            self.rid, self.parts, self.total = rid, [], total
        if rid != self.rid or idx != len(self.parts) or total != self.total:
            self.rid, self.parts = None, []          # out of step: wait for the resend
            return None
        self.parts.append(bytes(chunk[CHUNK_HDR:]))
        if len(self.parts) == self.total:
            blob, self.rid, self.parts = b"".join(self.parts), None, []
            return blob
        return None


def decode_status(b):
    b = bytes(b)
    if len(b) < 20:
        return None
    st, reason, nxt, queue, flags, dc4, phase_s, hr, pi100, last_id, batt, fw = \
        struct.unpack_from("<BBHBBHBBHIHB", b, 0)
    return {"state": st, "state_text": STATES[st] if st < len(STATES) else str(st),
            "reason": reason, "reason_text": REASON_TEXT.get(reason, ""),
            "next_s": nxt, "queue": queue, "time_synced": bool(flags & 1),
            "paused": bool(flags & 2), "psram": bool(flags & 4), "sending": bool(flags & 8),
            "dc_ir": dc4 * 4, "phase_s": phase_s, "hr": hr, "pi": pi100 / 100.0,
            "last_id": last_id, "batt_mv": batt, "fw_minor": fw}


def write_capture(r, folder, cuff=None, site="finger", fw="", note=""):
    """Save one reading as a capture in the recorder's CSV format. The clip
    already dropped its warm-up (r['settle_s'] seconds) before sending, so the
    analysis uses the whole reading."""
    os.makedirs(folder, exist_ok=True)
    t = datetime.fromtimestamp(r["started_at"])
    name = f"ble_finger_{t:%Y%m%d_%H%M%S}_r{r['id']}.csv"
    path = os.path.join(folder, name)
    fs = float(r["fs_out"])
    lines = ["# ppg_ble_receiver.py capture",
             f"# recorded_at: {t.isoformat(timespec='seconds')}",
             f"# site: {site}", "# emitter: red+ir (dual)"]
    if cuff:
        lines += [f"# cuff_sbp_mmhg: {cuff[0]:g}", f"# cuff_dbp_mmhg: {cuff[1]:g}"]
    lines += [f"# notes: {note}", "# nominal_fs_hz: 100.0", f"# measured_fs_hz: {fs:.4f}",
              f"# duration_s: {r['n'] / fs:.2f}", f"# samples: {r['n']}",
              f"# sensor_fs_hz: {r['fs_raw']:.3f}", "# decimation: 4 (on the clip)",
              f"# settle_discarded_s: {r['settle_s']}",
              f"# device_reading_id: {r['id']}",
              f"# device_flags: {r['flags']} ({','.join(r['flag_names']) or 'none'})",
              f"# device_reason: {r['reason_text']}",
              f"# device_clipped: {r['clipped_ir']}",
              f"# device_drift_pct_per_min: {r['drift_pct_min']:.3f}",
              f"# device_hr_bpm: {r['hr_bpm']:.1f}", f"# device_pi_pct: {r['pi_ir']:.3f}",
              f"# led_red_code: {r['led_red']}", f"# led_ir_code: {r['led_ir']}",
              "# adc_full_scale: 262143", f"# board_fw: {fw}", "# recorder: BLE v1"]
    with open(path, "w", newline="") as fh:
        fh.write("\n".join(lines) + "\nsample,t_s,red,ir\n")
        for i in range(r["n"]):
            fh.write(f"{i},{i / fs:.5f},{r['red'][i]:.3f},{r['ir'][i]:.3f}\n")
    return path


def add_cuff(path, sbp, dbp):
    """Write a cuff reading into an existing capture's header."""
    with open(path) as fh:
        lines = fh.readlines()
    lines = [ln for ln in lines if not ln.startswith(("# cuff_sbp_mmhg", "# cuff_dbp_mmhg"))]
    at = next(i for i, ln in enumerate(lines) if ln.startswith("# emitter"))
    lines[at + 1:at + 1] = [f"# cuff_sbp_mmhg: {sbp:g}\n", f"# cuff_dbp_mmhg: {dbp:g}\n"]
    with open(path, "w", newline="") as fh:
        fh.writelines(lines)


# ---------------------------------------------------------------- the link --
async def run(args):
    try:
        from bleak import BleakClient, BleakScanner
    except ImportError:
        sys.exit("bleak is not installed:  py -3 -m pip install bleak")

    print("looking for the clip (PPG-BP-xxxx) ...")
    dev = await BleakScanner.find_device_by_filter(
        lambda d, ad: (d.name or "").startswith("PPG-BP") or
        SERVICE_UUID in [u.lower() for u in (ad.service_uuids or [])], timeout=20.0)
    if dev is None:
        sys.exit("not found. Is the clip powered, the antenna on, and no phone connected to it?")
    print(f"found {dev.name} ({dev.address})")

    loop = asyncio.get_running_loop()
    commands = asyncio.Queue()

    def console():
        for line in sys.stdin:
            loop.call_soon_threadsafe(commands.put_nowait, line.strip())
    threading.Thread(target=console, daemon=True).start()

    last_file = {"path": None}
    reasm = Reassembler()
    stop = asyncio.Event()

    while not stop.is_set():
        disconnected = asyncio.Event()
        try:
            async with BleakClient(dev, disconnected_callback=lambda c: disconnected.set()) as client:
                info = (await client.read_gatt_char(INFO_UUID)).decode(errors="replace")
                fw = ""
                try:
                    import json
                    fw = json.loads(info).get("fw", "")
                except ValueError:
                    pass
                print(f"connected  |  {fw}")
                await client.write_gatt_char(CONTROL_UUID, struct.pack("<BI", CMD["time"],
                                                                       int(time.time())), True)
                if any(v is not None for v in (args.sleep, args.warmup, args.read)):
                    await client.write_gatt_char(CONTROL_UUID, struct.pack(
                        "<BHBBB", CMD["schedule"], args.sleep or 120, args.warmup or 10,
                        0, args.read or 20), True)

                async def on_status(_, data):
                    s = decode_status(data)
                    if s and args.verbose:
                        print(f"  [{s['state_text']}] next {s['next_s']} s, queue {s['queue']}, "
                              f"DC {s['dc_ir']}, last HR {s['hr']}")

                async def on_data(_, data):
                    blob = reasm.feed(data)
                    if blob is None:
                        return
                    try:
                        r = decode_blob(blob)
                    except BlobError as e:
                        print(f"  !! bad reading ({e}) -- the clip will resend it")
                        return
                    await client.write_gatt_char(CONTROL_UUID, struct.pack("<BI", CMD["ack"], r["id"]), True)
                    path = write_capture(r, args.out, fw=fw)
                    last_file["path"] = path
                    t = datetime.fromtimestamp(r["started_at"])
                    print(f"\nreading #{r['id']}  {t:%H:%M:%S}  HR {r['hr_bpm']:.0f}  "
                          f"PI {r['pi_ir']:.2f}%  regularity {r['periodicity']:.2f}  "
                          f"-> {os.path.basename(path)}")
                    if r["reason"] == 2:
                        print(f"  the clip stopped reading the sensor for {r['max_gap_ms']} ms "
                              f"({r['fifo_overflows']} lost; the sensor holds 80 ms)"
                              if r.get("max_gap_ms") else
                              "  samples lost and not recoverable: update the clip to firmware rev6")
                    print(f"  clip says: {r['reason_text']}"
                          + (f"  [{', '.join(r['flag_names'])}]" if r['flag_names'] else ""))
                    if args.predict:
                        predict(path, args)

                await client.start_notify(STATUS_UUID, on_status)
                await client.start_notify(DATA_UUID, on_data)
                print("receiving.  Commands: m = measure now, c 128/82 = cuff for the last "
                      "reading, p/r = pause/resume, s = status, q = quit")
                while not disconnected.is_set() and not stop.is_set():
                    try:
                        cmd = await asyncio.wait_for(commands.get(), 1.0)
                    except asyncio.TimeoutError:
                        continue
                    await handle(cmd, client, last_file, stop, args)
        except Exception as e:                                   # dropped link: reconnect
            if stop.is_set():
                break
            print(f"  link lost ({type(e).__name__}: {e}); reconnecting ...")
            await asyncio.sleep(2)
        else:
            if not stop.is_set():
                print("  disconnected; reconnecting ...")
                await asyncio.sleep(2)


async def handle(cmd, client, last_file, stop, args):
    if not cmd:
        return
    c = cmd.split()
    if c[0] == "q":
        stop.set()
    elif c[0] == "m":
        await client.write_gatt_char(CONTROL_UUID, bytes([CMD["measure"]]), True)
        print("  measuring now -- keep still while the board LED is lit")
    elif c[0] in ("p", "r"):
        await client.write_gatt_char(CONTROL_UUID, bytes([CMD["pause" if c[0] == "p" else "resume"]]), True)
        print("  paused" if c[0] == "p" else "  resumed")
    elif c[0] == "s":
        s = decode_status(await client.read_gatt_char(STATUS_UUID))
        print(f"  {s}")
    elif c[0] == "c" and len(c) == 2 and "/" in c[1]:
        if not last_file["path"]:
            print("  no reading yet")
            return
        sbp, dbp = (float(v) for v in c[1].split("/"))
        add_cuff(last_file["path"], sbp, dbp)
        print(f"  cuff {sbp:g}/{dbp:g} written into {os.path.basename(last_file['path'])}"
              " (move it to ind_data_train to calibrate on it, or keep it as a test)")
        if args.predict:
            predict(last_file["path"], args)
    else:
        print("  commands: m, c 128/82, p, r, s, q")


def predict(path, args):
    """Run the shared pipeline (ppg_calib predict-ml) on the saved reading."""
    calib = os.path.join(HERE, "ppg_calib.py")
    if not os.path.exists(calib):
        calib = os.path.join(HERE, "..", "core", "ppg_calib.py")
    cmd = [sys.executable, calib, "predict-ml", path]
    if args.model:
        cmd += ["--model", args.model]
    out = subprocess.run(cmd, capture_output=True, text=True)
    keep = [ln for ln in out.stdout.splitlines()
            if ln.strip().startswith(("t(s)", "median", "vs cuff", "combination")) or "r=" in ln
            or "REJECTED" in ln or "ALERT" in ln]
    print("\n".join("  " + ln.strip() for ln in keep) or out.stdout[-800:] or out.stderr[-800:])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="ble_readings", help="folder for the saved readings")
    ap.add_argument("--predict", action="store_true",
                    help="run ppg_calib predict-ml on every reading (needs ppg_bp_model.json)")
    ap.add_argument("--model", default=None, help="ppg_bp_model.json")
    ap.add_argument("--sleep", type=int, default=None, help="seconds between readings (default 120)")
    ap.add_argument("--warmup", type=int, default=None,
                    help="seconds dropped at the start of each reading, 5-60 (default 10)")
    ap.add_argument("--read", type=int, default=None, help="seconds kept and analysed, 20-60 (default 20)")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every status update")
    args = ap.parse_args()
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
