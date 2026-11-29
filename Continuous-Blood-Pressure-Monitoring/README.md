# PPG blood pressure — the three parts

```
 ┌──────────────── CLIP ────────────────┐   Bluetooth LE   ┌──────────── PHONE ────────────┐   HTTPS (next)   ┌──────── CLOUD ────────┐
 │ MAX30102 + XIAO ESP32-S3             │ ───────────────► │ receives + checks readings    │ ───────────────► │ trains on VitalDB     │
 │ sleep 2 min → settle → record 30 s   │  readings (100   │ quality gate (training code)  │  cuff-labelled   │ multi-reading study   │
 │ 400→100 Hz, int16, quick checks      │  Hz red+IR) and  │ BP model + your calibration   │  readings        │ fine-tunes, publishes │
 │ queue + resend until acknowledged    │  status          │ shows BP, alerts, history     │ ◄─────────────── │ ppg_bp_model.json     │
 │                                      │ ◄─────────────── │ cuff entry, schedule          │  model updates   │                       │
 └──────────────────────────────────────┘  time, schedule, └───────────────────────────────┘                  └───────────────────────┘
                                           measure-now, ACK
```

| Folder | Runs on | What |
|---|---|---|
| `device/ppg_ble_node/` | XIAO ESP32-S3 | **The clip firmware.** `ppg_ble_node.ino` (schedule, Bluetooth, queue), `sensor.h` (MAX30102, same settings as before), `dsp.h` (400→100 Hz, checks, packing), `protocol.h` (what goes over the air) |
| `device/test/` | PC | Runs the firmware's own `dsp.h` on a recorded capture and checks it against the analysis code |
| `phone/ppg_phone.html` | phone (Chrome, Android) | **The phone app, first version:** connects, shows the clip's state, receives and checks readings, waveform, cuff entry, saves files |
| `phone/ppg_ble_receiver.py` | laptop | The same receiver in Python — stands in for the phone and runs the model on every reading |
| `core/` | phone **and** cloud | `ppg_model.py`, `ppg_calib.py`: the one signal path (resampling, features, quality gate), the model, personal calibration. Shared, never duplicated |
| `cloud/` | PC / server | `vitaldb_fetch.py`, `ppg_train.py`, `run_pipeline.py/.bat`: data, training, the multi-reading study |
| `bench/` | PC, by USB cable | `ppg_dual_v2.ino` + `ppg_record_v2.py`: the wired 400 Hz recorder used so far. Still useful for lab captures |

Everything also still runs from one flat folder (like `Hellyeah-2`): the scripts look for the shared code beside themselves first, then in `../core`.

---

## 1. Hardware

**Wiring is unchanged** from `ppg_dual_v2`:

| MAX30102 module | XIAO ESP32-S3 |
|---|---|
| VIN | 3V3 |
| GND | GND |
| SDA | D9 (GPIO8) — or D10, the firmware tries both |
| SCL | D10 (GPIO9) — or D9 |

**Add the antenna.** The XIAO ESP32-S3 has a U.FL connector and ships with a small external antenna; press it onto the connector. Without it, Bluetooth range is a few centimetres.

**Power.**
- *USB* — simplest for the course demo (a power bank works).
- *LiPo battery* — a 3.7 V single cell soldered to the BAT+ / BAT− pads under the board (negative on the side nearest the USB socket); the XIAO charges it from USB. The standard XIAO cannot measure its own battery voltage. To report it, solder two equal resistors (e.g. 220 kΩ + 220 kΩ, with 100 nF from the midpoint to GND) from BAT+ to GND, the midpoint to **D0**, and set `#define BATT_ADC_PIN 1` in `ppg_ble_node.ino`.
- The firmware runs the CPU at 80 MHz and switches the sensor off between readings, but keeps the Bluetooth link up and does not yet use the chip's light-sleep mode. Measure the current with a USB power meter before choosing a battery; Seeed quotes about 27 mA in modem-sleep and 2 mA in light-sleep for this board.

**The board LED (GPIO21):** blinking slowly = settling, **steady = recording, keep still**, fast blinks = "Blink LED" from the phone, a flash every second = sensor not found.

## 2. Flash the firmware

Arduino IDE → Board: **XIAO_ESP32S3** (esp32 core 3.x; compiled here against 3.3.13 with no warnings).
`Tools → USB CDC On Boot: Enabled`. Optional: `Tools → PSRAM: OPI PSRAM` (queue of 64 readings and readings up to 60 s instead of 6 and 30 s).
No extra libraries. Open `device/ppg_ble_node/ppg_ble_node.ino` (the four files must stay together in that folder) and upload.

Serial Monitor at 115200 should show:

```
=== PPG BLE node ===
fw v3 rev1 2026-11-29  BLE node  red+IR 100 Hz  adc8192
PSRAM no, queue 6 readings, schedule: sleep 120 s, settle 15-60 s, read 30 s
MAX30102 found (SDA GPIO8, SCL GPIO9, part 0x15)
Bluetooth: advertising as PPG-BP-1A2B
[5] settling
[21] recording 30 s (settled after 16 s)
[52] reading #1: 3100 samples @ 99.43 Hz, DC 82751, PI 1.28%, HR 70, regularity 0.83, ...
```

Serial commands: `m` measure now, `p` pause/resume, `s` status, `h` help. The first reading starts 5 s after power-up.

## 3. Test the Bluetooth link — in this order

**a. Any phone, no code: nRF Connect** (free, Android/iOS). Scan → `PPG-BP-xxxx` → Connect. You should see one custom service with four characteristics. Read the last one (INFO): it returns JSON with the firmware version and schedule. This proves the radio, the antenna and the service are fine.

**b. Laptop as the phone: `phone/ppg_ble_receiver.py`** (Windows 10/11 with Bluetooth, macOS, Linux)

```
py -3 -m pip install bleak
py -3 ppg_ble_receiver.py --predict
```

It finds the clip, syncs the time, and saves every reading as a capture in `ble_readings\` — the same CSV format as the wired recorder, so `ppg_calib.py predict-ml`, `personalize` and the database work on them unchanged. With `--predict` it prints the BP estimate for each reading (needs `ppg_bp_model.json`, `ppg_personal.json` and `ppg_profile.json` beside it). While it runs: `m` measure now, `c 128/82` = the cuff reading taken *during* the last reading (written into its file), `p`/`r` pause/resume, `q` quit.

**c. The phone: `phone/ppg_phone.html`** — Chrome on **Android** (Web Bluetooth). Bluetooth in a web page needs a secure page, so open it one of these ways:

- **GitHub Pages (recommended):** create a public repository, upload `ppg_phone.html` (rename it `index.html`), Settings → Pages → deploy from the main branch. Open `https://<you>.github.io/<repo>/` on the phone. Works anywhere, and Chrome can add it to the home screen.
- **Quick test from the laptop:** in the folder, `py -3 -m http.server 8000`; on the laptop open `http://localhost:8000/ppg_phone.html` in Chrome or Edge (localhost counts as secure). On an Android phone on the same Wi-Fi: open `chrome://flags/#unsafely-treat-insecure-origin-as-secure`, add `http://<laptop-ip>:8000`, relaunch, then open that address.
- iPhone: Safari has no Web Bluetooth; the free **Bluefy** browser does.

Tap **Connect to clip** → pick `PPG-BP-xxxx`. Only one central can be connected at a time: disconnect nRF Connect or the laptop receiver first. The page keeps readings across reloads, lets you add the cuff reading to any reading, and **Save file** writes the capture CSV for the analysis tools.

## 4. What crosses the link

GATT service `8f1d0001-…` with four characteristics (full detail: `device/ppg_ble_node/protocol.h`):

| | Direction | Content |
|---|---|---|
| STATUS | clip → phone, every 2 s | state (asleep / settling / recording), seconds to the next reading, queue, last pulse rate and perfusion, last quality verdict |
| DATA | clip → phone | one **reading** per burst: 96-byte header + 3100 × int16 red + 3100 × int16 IR + CRC-32 ≈ 12.5 kB, cut into packets to fit the link (well under a second once the phone negotiates large packets) |
| CONTROL | phone → clip | measure now, schedule, time, **ACK**, resend, pause/resume, clear, blink |
| INFO | read | JSON: firmware, sensor settings, schedule |

**Nothing is lost when the phone is away.** Readings stay in the clip's queue until the phone confirms one with ACK after checking its CRC; anything unconfirmed is sent again, including after a reconnect. The clip keeps the radio quiet while it records.

**The header** carries what the analysis needs and what the wearer needs: the measured sensor rate (the MAX30102 runs at about 397.7 Hz, not 400 Hz), the settle time already waited, LED currents, DC level, drift, clipped-sample count, perfusion, pulse rate, rhythm regularity, motion score, and a single plain-language verdict ("No finger detected — slide the finger fully into the clip.", "Motion artefact — keep still for the whole 30 s.", …).

## 5. What the clip does to the signal — and what it deliberately does not

1. **400 → 100 Hz with exactly scipy's filter** (`resample_poly(x, 1, 4, padtype="line")`: 81-tap Kaiser FIR, signal extended along the line through its first and last samples). The training data was stored at 100 Hz, so this is the first step of the shared signal path, done on the board: four times less to send, nothing changed. It runs as the samples arrive, so the 400 Hz data is never stored.
2. **int16 with a per-reading scale and offset**, the same packing as the VitalDB training windows.
3. **Quick checks** so the wearer hears within a second what to fix. The phone's quality gate (the code the model was trained with) has the final word.

Feature extraction and the model stay on the phone, in the Python code the model was trained with. A C copy of the feature code would be a second signal path, and it would drift.

**Verified on your real capture** (`99989c91…`, 15–46 s), by compiling the firmware's `dsp.h` on a PC and running `device/test/`:

| Check | Result |
|---|---|
| clip's 100 Hz output vs scipy | max difference 0.0008 counts (pulse swing 2,441) |
| packing vs the training data's | ≤ 1 int16 step |
| DC, drift, clipping vs `ppg_calib` | identical |
| features, clip reading vs raw 400 Hz file | median difference 0.00 %, beat template r = 1.000000 |
| BP estimate, clip reading vs raw file | identical to 0.1 mmHg (calibration-free and calibrated) |
| phone page decode vs Python decoder | ≤ 0.0005 counts; corrupted reading rejected; ACK sent; survives reload |

## 6. One change in the shared code — re-run `personalize` once

Testing the clip path exposed that going straight from 397.7 Hz to 100 Hz (what the analysis did for wired captures) and going 397.7 → 99.4 Hz on the clip → 100 Hz on the phone gave the same 30 s **different** features: about 4 % on the shape features, mostly second-derivative ones, and up to 10 mmHg on one calibration-free estimate. Both are clean low-pass filters, but the features react to the 40–50 Hz band, which holds only sensor noise.

`core/ppg_model.py` now brings any input near a whole multiple of 100 Hz down by that whole number first, exactly like the clip. Wired captures and clip readings now take **one identical path**, which the table above shows. VitalDB data enters at 100 Hz and is untouched, so **the trained model stays valid**.

Your personal calibration was computed the old way, so `predict-ml` will ask you to rebuild it:

```
py -3 ppg_calib.py personalize ind_data_train --save
```

It takes seconds. Predictions on the earlier test file (127/88 vs cuff 132/83) will shift by a few mmHg. On your capture, the shift on one calibrated estimate was 3 mmHg.

`ppg_calib.py` also now reads clip readings correctly. The clip has already let the contact settle, so the 15 s start-trim is not applied twice (header `settle_discarded_s`). Clipping is taken from the clip's own count at 400 Hz (`device_clipped`), because filtering hides it at 100 Hz.

## 7. Troubleshooting

| Symptom | Likely cause |
|---|---|
| `PPG-BP-xxxx` not in the scan list | antenna not attached; another device already connected; board not powered |
| connects, but no readings | the phone/receiver did not subscribe to DATA; check the clip's Serial Monitor for `reading #` lines |
| "No finger detected" every cycle | finger not fully in; IR DC under 20 000 counts even at the highest LED current |
| "Signal still settling" / "never settled" | clip pressure too high or changing; finger cold; raise *Settle* or relax the hand |
| page says Bluetooth unavailable | not Chrome, or not a secure page (see 3c) |
| `predict-ml` says *older signal path* | run `personalize … --save` once (section 6) |

## 8. Next steps

- **Phone, step 2:** run `core/` inside the page with Pyodide (Python in the browser: numpy, scipy and pandas are available). Then each reading gets its BP estimate on the phone from the same code, with no laptop.
- **Cloud link:** the phone uploads cuff-labelled readings and downloads `ppg_bp_model.json` / multi-reading settings.
- **Power:** light-sleep between readings, then measure battery life.
