#!/usr/bin/env python3
"""
ppg_record.py -- capture raw PPG to a CSV file

Only needs pyserial:   pip install pyserial

USAGE
    python ppg_record_v2.py COM11 --site wrist --seconds 120
    python ppg_record_v2.py COM11 --site finger --sbp 118 --dbp 76

REQUIRES ppg_dual_v2.ino ON THE BOARD. It records BOTH wavelengths at once,
so there is no --emitter: red and infrared arrive together in every frame.

CUFF READINGS
  Pass --sbp / --dbp / --map / --cuff-hr and they go into the CSV header.
  A capture with no reference attached can never be used for calibration
  afterwards, because you will not remember what your pressure was. Take the
  cuff reading on the OTHER arm, simultaneously -- a cuff occludes the limb
  it is on, which would flatten a PPG downstream of it.

Close the Arduino Serial Monitor and Plotter first -- only one program can
hold the port.

WHAT IT DOES
  1. Confirms the board is running the v2 dual-wavelength sketch.
  2. Lets the AGC run for a warm-up period with the sensor already in place,
     so the LED current settles to the site.
  3. Freezes the AGC, so the current cannot step mid-capture and put a cliff
     in the waveform.
  4. Records raw samples for the requested duration.
  5. Prints a quality summary, so you know whether the capture is worth
     keeping before you go to the trouble of analysing it.

OUTPUT
  A CSV with a '#' comment header carrying the metadata, then four columns:
      sample, t_s, red, ir
  Both are raw 18-bit ADC counts, sampled about 400 us apart within the same
  frame -- far tighter than any motion they are meant to share.

  pandas reads it with:  pd.read_csv(path, comment='#')
"""

import argparse
import sys
import time
from datetime import datetime

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    print("pyserial is not installed. Run:  pip install pyserial")
    sys.exit(1)

FS_NOMINAL = 400.0
FULL_SCALE = 262143


# --------------------------------------------------------------- helpers ---
def read_status_line(ser, timeout=1.5):
    """Wait for the board's next '#' status echo."""
    end = time.time() + timeout
    while time.time() < end:
        line = ser.readline()
        if not line:
            continue
        text = line.decode("ascii", errors="ignore").strip()
        if text.startswith("#"):
            return text
    return ""


def set_toggle(ser, cmd, want, label):
    """The board's 'a' and 'l' commands are toggles, not setters.

    Send once, read the echo, and send again if it landed on the wrong state.
    Guessing the current state is how you end up recording with a frozen LED
    at the wrong current, or the wrong wavelength entirely.
    """
    for _ in range(3):
        ser.write(cmd)
        time.sleep(0.15)
        echo = read_status_line(ser)
        if want.lower() in echo.lower():
            print(f"  {label}: {echo.lstrip('# ')}")
            return True
        if not echo:
            break
    print(f"  !! could not set {label} -- is the latest sketch flashed?")
    return False


def percentile(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    i = int(len(sorted_vals) * p)
    return sorted_vals[min(i, len(sorted_vals) - 1)]


# ------------------------------------------------------------------ main ---
def main():
    ap = argparse.ArgumentParser(description="Record raw PPG to CSV")
    ap.add_argument("port", help="serial port, e.g. COM3")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--seconds", type=float, default=60.0,
                    help="recording length (default 60)")
    ap.add_argument("--site", default="unknown",
                    help="finger, wrist, or whatever you are testing")
    ap.add_argument("--sbp", type=float, default=None,
                    help="cuff systolic, mmHg, taken on the OTHER arm")
    ap.add_argument("--dbp", type=float, default=None, help="cuff diastolic")
    ap.add_argument("--map", dest="mapval", type=float, default=None,
                    help="cuff mean arterial pressure if your monitor reports it")
    ap.add_argument("--cuff-hr", type=float, default=None, help="cuff pulse rate")
    ap.add_argument("--warmup", type=float, default=180.0,
                    help="max seconds to wait for the baseline to settle "
                         "(default 180; tissue blanching under a strap takes "
                         "1-3 minutes to equilibrate)")
    ap.add_argument("--max-drift", type=float, default=25.0,
                    help="counts/s of baseline drift accepted before recording "
                         "(default 25; above this the tissue is still settling "
                         "and beat consistency suffers)")
    ap.add_argument("--notes", default="",
                    help="anything about posture, pressure, strap, etc.")
    ap.add_argument("--out", default=None, help="output filename")
    args = ap.parse_args()

    out = args.out or (
        f"ppg2_{args.site}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )

    print("ports on this machine:")
    for p in list_ports.comports():
        print(f"   {p.device}   {p.description}")
    print()

    try:
        ser = serial.Serial(args.port, args.baud, timeout=1)
    except Exception as e:
        print(f"could not open {args.port}: {e}")
        print("is the Arduino Serial Monitor or Plotter still open?")
        sys.exit(1)

    print(f"opened {args.port}, letting the board settle...")
    time.sleep(2.0)
    ser.reset_input_buffer()

    ser.write(b"d")                      # diagnostics mode while we set up
    time.sleep(0.2)
    ser.reset_input_buffer()

    # Ask the board which build it is running. Running an old sketch against a
    # new host script produces behaviour that looks like a hardware fault.
    ser.write(b"h")
    time.sleep(0.4)
    fw = ""
    deadline = time.time() + 1.5
    while time.time() < deadline:
        ln = ser.readline().decode("ascii", errors="ignore").strip()
        if not ln:
            continue
        if "fw " in ln:
            fw = ln.lstrip("# ")
            break
    ser.reset_input_buffer()

    print()
    if fw:
        print(f"board firmware: {fw}")
    else:
        print("!! the board did not report a firmware version.")
        print("   Flash ppg_dual_v2.ino, and check the sketch folder for a")
        print("   duplicate .ino -- Windows renames rather than overwrites.")
        ser.close()
        sys.exit(1)
    if "v2" not in fw:
        print("!! that is the v1 single-wavelength sketch.")
        print("   This recorder needs ppg_dual_v2.ino. Its CSV is 'red,ir',")
        print("   which looks identical to v1's 'raw,filtered' to a parser --")
        print("   hence the version check rather than guessing.")
        ser.close()
        sys.exit(1)

    print("\nconfiguring:")
    set_toggle(ser, b"a", "AGC ON", "AGC")    # make sure it is ON for warm-up

    # ---- warm up -----------------------------------------------------------
    print(f"\n>>> PUT THE SENSOR ON YOUR {args.site.upper()} NOW <<<")
    print("    Rest the limb on a table. Do not hold the sensor by hand.")
    print(f"    Waiting for the AGC to settle (up to {args.warmup:.0f} s).\n")

    # Two conditions, not one.
    #
    # DC in range is necessary but nowhere near sufficient. Sustained strap
    # pressure pushes blood out of the compressed tissue, so less light is
    # absorbed and the DC climbs for one to three minutes before it settles.
    # Recording during that ramp costs you beat consistency: in a measured
    # capture, a 10 s window drifting +121 counts/s scored r=0.70 while a
    # window drifting +9 counts/s on the same wrist scored r=0.95.
    #
    # So also require the drift to have flattened. The drift estimate comes
    # from a least-squares slope over the last ~10 diagnostic lines.
    DC_LO, DC_HI = 35000, 210000
    end = time.time() + args.warmup
    last_dc = None
    settled = 0
    hist = []          # (t, dc) for the drift estimate

    def drift_of(h):
        if len(h) < 6:
            return None
        ts = [p[0] for p in h]
        ds = [p[1] for p in h]
        n = len(ts)
        mt, md = sum(ts) / n, sum(ds) / n
        num = sum((t - mt) * (d - md) for t, d in zip(ts, ds))
        den = sum((t - mt) ** 2 for t in ts)
        return num / den if den else None

    t_start = time.time()
    while time.time() < end:
        remaining = end - time.time()
        line = ser.readline().decode("ascii", errors="ignore").strip()
        if not line:
            time.sleep(0.05)
            continue
        if line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) > 1 and parts[0] in ("IR", "RED"):
            try:
                last_dc = float(parts[1])
            except ValueError:
                last_dc = None
                print(f"  [{remaining:4.0f}s] {line}")
                continue

            hist.append((time.time() - t_start, last_dc))
            hist = hist[-10:]
            dr = drift_of(hist)

            in_band = DC_LO <= last_dc <= DC_HI
            flat = dr is not None and abs(dr) <= args.max_drift
            if in_band and flat:
                settled += 1
            else:
                settled = 0

            dtxt = f"drift {dr:+6.1f}/s" if dr is not None else "drift   ---- "
            flag = f"  settled {settled}/3" if settled else ""
            print(f"  [{remaining:4.0f}s] {line}  {dtxt}{flag}")

            if settled >= 3:
                print(f"\n  Baseline flat ({dr:+.1f} counts/s) and DC in range.")
                break
        else:
            print(f"  [{remaining:4.0f}s] {line}")

    # Abort before wasting a minute recording nothing. A DC of exactly zero
    # means no FIFO data is arriving, which is a wiring problem, not a light
    # problem -- raising the LED current will not help.
    if last_dc is None:
        print("\n!! the board sent no diagnostic lines.")
        print("   Is the latest sketch flashed? Open the Serial Monitor and reset.")
        ser.close()
        sys.exit(1)
    if last_dc <= 0:
        print("\n!! DC level is zero -- the sensor is not sending any data.")
        print("   This is wiring, not light. Check:")
        print("     VIN -> 3V3,  GND -> GND,  two signal wires on D9 and D10")
        print("   Then open the Serial Monitor, press reset, and read the I2C scan.")
        print("   It should report:  device at 0x57 <- MAX3010x")
        ser.close()
        sys.exit(1)

    if settled < 3:
        dr = drift_of(hist)
        print(f"\n!! Never settled. Last DC {last_dc:,.0f}"
              + (f", drift {dr:+.1f} counts/s." if dr is not None else "."))
        if last_dc > DC_HI:
            print("   Still saturated. Press lighter, or raise --warmup.")
        elif last_dc < DC_LO:
            print("   Too dark. Check placement and contact.")
        else:
            print("   DC is in range but still drifting, so the tissue is")
            print("   still settling under the strap. Options:")
            print("     - loosen the strap a little and wait longer")
            print("     - raise --warmup")
            print("     - raise --max-drift if you accept lower consistency")
        print("   Not recording -- the capture would not be usable.")
        ser.close()
        sys.exit(1)

    # ---- freeze and record -------------------------------------------------
    start_drift = drift_of(hist)
    set_toggle(ser, b"a", "AGC OFF", "AGC")
    ser.write(b"c")
    time.sleep(0.3)
    ser.reset_input_buffer()

    print(f"\nrecording {args.seconds:.0f} s -> {out}")
    print("hold still...\n")

    samples = []          # (red, ir)
    events = []
    t0 = time.time()
    t_end = t0 + args.seconds
    last_report = t0

    try:
        while time.time() < t_end:
            line = ser.readline()
            if not line:
                continue
            text = line.decode("ascii", errors="ignore").strip()
            if not text:
                continue
            if text.startswith("#"):
                events.append((round(time.time() - t0, 2), text))
                continue
            parts = text.split(",")
            if len(parts) != 2:
                continue
            try:
                samples.append((int(parts[0]), int(parts[1])))
            except ValueError:
                continue

            now = time.time()
            if now - last_report >= 2.0:
                last_report = now
                el = now - t0
                print(f"  {el:5.1f}s / {args.seconds:.0f}s   "
                      f"{len(samples):6d} samples   "
                      f"{len(samples) / el:5.0f} Hz", end="\r")
    except KeyboardInterrupt:
        print("\ninterrupted -- saving what we have")

    elapsed = time.time() - t0
    ser.write(b"d")
    time.sleep(0.1)
    ser.write(b"a")        # AGC back on so the board is usable afterwards
    time.sleep(0.1)
    ser.close()

    if not samples:
        print("\n\nNO DATA CAPTURED.")
        print("The board accepted the commands but sent no samples. Either the")
        print("sensor stopped responding mid-capture, or the sketch predates the")
        print("'c' command. Open the Serial Monitor and press reset to check.")
        sys.exit(1)

    fs_actual = len(samples) / elapsed

    # ---- quality summary ---------------------------------------------------
    reds = [s[0] for s in samples]
    irs = [s[1] for s in samples]
    dc_red = sum(reds) / len(reds)
    dc = sum(irs) / len(irs)            # IR is the primary channel

    # Both columns are raw counts in v2, so there is no pre-filtered channel
    # to take a percentile range from. Remove the baseline with a 2 s moving
    # mean -- comfortably longer than a beat, unlike the 0.25 s kernel that
    # silently discarded 73 % of the pulse in an earlier version of this.
    def ac_of(vals):
        k = max(int(2.0 * FS_NOMINAL), 40)
        if len(vals) < 3 * k:
            return 0.0
        out, run, q = [], 0.0, []
        for i, v in enumerate(vals):
            run += v; q.append(v)
            if len(q) > k:
                run -= q.pop(0)
            if len(q) == k:
                out.append(v - run / k)
        out = sorted(out[k:-k]) if len(out) > 2 * k else sorted(out)
        return percentile(out, 0.98) - percentile(out, 0.02)

    ac = ac_of(irs)
    ac_red = ac_of(reds)
    pi = 100.0 * ac / dc if dc > 0 else 0.0
    pi_red = 100.0 * ac_red / dc_red if dc_red > 0 else 0.0

    # ---- write -------------------------------------------------------------
    with open(out, "w", newline="") as f:
        f.write(f"# ppg_record_v2.py capture\n")
        f.write(f"# recorded_at: {datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"# site: {args.site}\n")
        f.write(f"# emitter: red+ir (dual)\n")
        for key, val in (("cuff_sbp_mmhg", args.sbp), ("cuff_dbp_mmhg", args.dbp),
                         ("cuff_map_mmhg", args.mapval), ("cuff_hr_bpm", args.cuff_hr)):
            if val is not None:
                f.write(f"# {key}: {val:.0f}\n")
        f.write(f"# notes: {args.notes}\n")
        f.write(f"# nominal_fs_hz: {FS_NOMINAL}\n")
        f.write(f"# measured_fs_hz: {fs_actual:.2f}\n")
        f.write(f"# duration_s: {elapsed:.2f}\n")
        f.write(f"# samples: {len(samples)}\n")
        f.write(f"# dc_mean_ir: {dc:.1f}\n")
        f.write(f"# dc_mean_red: {dc_red:.1f}\n")
        f.write(f"# dc_pct_full_scale_ir: {100.0 * dc / FULL_SCALE:.1f}\n")
        f.write(f"# dc_pct_full_scale_red: {100.0 * dc_red / FULL_SCALE:.1f}\n")
        f.write(f"# ac_p2_p98_ir: {ac:.1f}\n")
        f.write(f"# ac_p2_p98_red: {ac_red:.1f}\n")
        f.write(f"# perfusion_index_pct_ir: {pi:.3f}\n")
        f.write(f"# perfusion_index_pct_red: {pi_red:.3f}\n")
        f.write(f"# adc_full_scale: {FULL_SCALE}\n")
        # Provenance. Without these two it is impossible to tell afterwards
        # whether the settle logic actually ran, or whether something moved
        # between settling and the start of the recording.
        f.write(f"# recorder: dual-wavelength v2\n")
        f.write(f"# board_fw: {fw}\n")
        f.write(f"# settle_drift_counts_per_s: "
                f"{start_drift:.1f}\n" if start_drift is not None
                else "# settle_drift_counts_per_s: unknown\n")
        f.write(f"# max_drift_allowed: {args.max_drift:.1f}\n")
        f.write(f"# warmup_limit_s: {args.warmup:.0f}\n")
        for t, e in events:
            f.write(f"# event {t}s {e.lstrip('# ')}\n")
        f.write("sample,t_s,red,ir\n")
        for i, (r, fl) in enumerate(samples):
            f.write(f"{i},{i / FS_NOMINAL:.5f},{r},{fl}\n")

    # ---- report ------------------------------------------------------------
    print("\n\n" + "=" * 58)
    print(f"saved {out}")
    print(f"  samples        {len(samples):,}  over {elapsed:.1f} s")
    print(f"  measured rate  {fs_actual:.1f} Hz  (nominal {FS_NOMINAL:.0f})")
    print(f"  IR   DC {dc:>9,.0f} ({100.0*dc/FULL_SCALE:4.0f}% FS)   PI {pi:.3f}%")
    print(f"  RED  DC {dc_red:>9,.0f} ({100.0*dc_red/FULL_SCALE:4.0f}% FS)   PI {pi_red:.3f}%")
    if events:
        print(f"  board events   {len(events)}")
        for t, e in events[:6]:
            print(f"     {t:5.1f}s  {e}")
    print()

    problems = []
    if fs_actual < FS_NOMINAL * 0.9:
        problems.append(f"sample rate low ({fs_actual:.0f} Hz) -- USB or timing issue")
    if max(dc, dc_red) > 0.85 * FULL_SCALE:
        problems.append("a channel is SATURATED -- press '-' and redo")
    if min(dc, dc_red) < 5000:
        problems.append("a channel is TOO DARK -- press '+' and redo")
    if pi < 0.08:
        problems.append("almost no pulsatile signal on IR -- check placement")
    if args.sbp is None and args.dbp is None and args.mapval is None:
        problems.append("no cuff reading attached (--sbp/--dbp/--map). Usable "
                        "for signal quality, useless for calibration later.")
    if any("LED current" in e for _, e in events):
        problems.append("LED current changed mid-capture -- there is a step in the data")

    if problems:
        print("PROBLEMS:")
        for p in problems:
            print(f"  - {p}")
        print("\nWorth redoing before sending this to be analysed.")
    else:
        print("Looks usable. Send me this file.")
    print("=" * 58)


if __name__ == "__main__":
    main()
