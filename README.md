# PPG blood pressure — the three parts

```
 ┌──────────────── CLIP ────────────────┐  Bluetooth LE   ┌──────────── PHONE ─────────────┐  phone hotspot   ┌──────── LAPTOP ("cloud") ────────┐
 │ MAX30102 + XIAO ESP32-S3             │ ──────────────► │ index.html (Chrome, Android)   │  (local Wi-Fi)   │ ppg_cloud_server.py              │
 │ sleep 2 min → settle → record 30 s   │ readings: 100 Hz│ Python in the page (Pyodide):  │ ───────────────► │ receives shared readings:        │
 │ 400→100 Hz, int16, quick checks      │ red+IR + status │ same quality gate, features    │ features only,   │   features + beat shape, cuff    │
 │ queue + resend until acknowledged    │                 │ and BP model as the laptop     │ after you agree  │ trains on VitalDB (ppg_train.py) │
 │                                      │ ◄────────────── │ BP, pulse, waveform, trend,    │ ◄─────────────── │ serves ppg_bp_model.json and     │
 │                                      │ time, schedule, │ cuff calibration, profile      │ model (asks;     │ ppg_personal.json                │
 └──────────────────────────────────────┘ measure-now, ACK└────────────────────────────────┘ forced at 3 mo.) └──────────────────────────────────┘
```

| Folder | Runs on | What |
|---|---|---|
| `device/ppg_ble_node/` | XIAO ESP32-S3 | **The clip firmware.** `ppg_ble_node.ino` (schedule, queue), `ble_link.h` (Bluetooth, for esp32 core 3.x and 4.x), `sensor.h` (MAX30102, same settings as before), `dsp.h` (400→100 Hz, checks, packing), `protocol.h` (what goes over the air) |
| `device/test/` | PC | Runs the firmware's own `dsp.h` on a recorded capture and checks it against the analysis code |
| `phone/index.html` | phone (Chrome, Android) | **The phone app.** Two tabs: *Readings* (status, BP, pulse, processed waveform, BP over time) and *Calibration* (your details, cuff readings, sharing with the laptop, model updates) |
| `phone/phone_bridge.py` | phone (inside the page) | Thin layer the page calls; all signal and model code is `core/` |
| `phone/ppg_ble_receiver.py` | laptop | The same receiver in Python — stands in for the phone and runs the model on every reading |
| `phone/test/` | PC | `test_app.py`: the app end to end in a headless browser (fake clip, real laptop server); `ppg_phone_v1.html`: the first app, kept only to test that its stored readings carry over |
| `core/` | phone **and** laptop | `ppg_model.py`, `ppg_calib.py`: the one signal path (resampling, features, quality gate), the model, personal calibration. Shared, never duplicated |
| `cloud/` | laptop | `ppg_cloud_server.py` (the phone app's server on the hotspot), `vitaldb_fetch.py`, `ppg_train.py`, `run_pipeline.py/.bat`: data, training, the multi-reading study |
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

Arduino IDE → Board: **XIAO_ESP32S3**, esp32 core **3.x or 4.x**. It compiles with no warnings against both 3.3.13 and 4.0.0. Core 4.0 replaced the Bluetooth library (`BLEDevice.h` → `BLE.h`), and `ble_link.h` picks the right one automatically.
`Tools → USB CDC On Boot: Enabled`. Optional: `Tools → PSRAM: OPI PSRAM` (queue of 64 readings and readings up to 60 s instead of 6 and 30 s).
No extra libraries. Open `device/ppg_ble_node/ppg_ble_node.ino` (the five files must stay together in that folder) and upload.

Serial Monitor at 115200 should show:

```
=== PPG BLE node ===
fw v3 rev3 2026-11-29  BLE node  red+IR 100 Hz  adc8192
PSRAM no, queue 6 readings, schedule: sleep 120 s, settle 0-60 s, read 30 s
MAX30102 found (SDA GPIO8, SCL GPIO9, part 0x15)
Bluetooth: advertising as PPG-BP-1A2B
[5] settling
[14] recording 30 s (settled after 9 s)
[45] reading #1: 3100 samples @ 99.43 Hz, DC 82751, PI 1.28%, HR 70, regularity 0.83, ...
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

**c. The phone:** the app, section 4.

## 4. The phone app (`phone/index.html`)

**Put four files in your GitHub Pages repository**, side by side at the top level, replacing the old `index.html`:

| File | From this package |
|---|---|
| `index.html` | `phone/index.html` |
| `phone_bridge.py` | `phone/phone_bridge.py` |
| `ppg_model.py` | `core/ppg_model.py` |
| `ppg_calib.py` | `core/ppg_calib.py` |

On GitHub: repository → **Add file → Upload files**, drop all four, **Commit changes**. Wait a minute, then open `https://<you>.github.io/<repo>/` in **Chrome on Android**. Only code goes on GitHub. Your readings, profile and cuff values stay in Chrome's storage on the phone, and on your laptop if you share them. Readings saved by the first version of the page are carried over and analysed.

**The first time it opens**, the page downloads Python for the browser (Pyodide 314.0.7 from cdn.jsdelivr.net, about 31 MB) and then keeps it in the browser cache. The line under the title shows progress: *Downloading the analysis…* → *Analysis ready*. Later opens take a few seconds. Do the first open on Wi-Fi or with mobile data you don't mind spending.

The page has **two tabs** in one page, because opening a second page would drop the Bluetooth link to the clip.

**Readings**
- The clip's state and countdown, **Connect**, **Measure now**.
- **Latest reading:** blood pressure, pulse, the 80 % range, mean arterial pressure, and whether it is calibrated. If the newest reading was rejected, it says why and keeps showing the last good one.
- **Processed waveform:** the last good reading after the analysis band-pass (0.4–12 Hz), with the detected beats, in 10 s pages, plus the average beat. Only the last good reading's waveform is kept for display.
- **Blood pressure over time:** systolic and diastolic over 1 day, 3 days, 1 week, 1 month, or any custom period. Filled dots are calibrated, hollow ones uncalibrated, diamonds are cuff readings. Tap the chart for a value. *Show as a table* lists the same readings.
- Recent readings, and the clip's controls (pause, blink, schedule) under *Clip controls and link details*.

**Calibration**
- **Your details:** name, age, sex, height, weight. The model needs the last four, so BP appears only once they are filled in.
- **Cuff reading:** entered against the latest good clip reading. Take it on the other arm during the clip's 30 s, or right after; the app warns if that reading is over 15 minutes old.
- **Calibration readings:** every cuff reading, editable and removable, plus readings imported from the laptop (**Import from laptop** reads its `ppg_personal.json`). Every estimate uses all of them, combined the way the training script's multi-reading study chose, and a reading is never calibrated on its own cuff value.
- **Share with your laptop** and **Model**: section 5.

**What is stored on the phone.** For every reading: its results, quality numbers and features. The recorded waveform is kept only while it is needed: for the last good reading, the newest reading, readings not analysed yet, and cuff readings (so they can be re-analysed if the analysis code changes). *Delete all readings* on the Calibration tab clears them; your details, the model and the laptop settings stay.

## 5. The laptop as the cloud (`cloud/ppg_cloud_server.py`)

The phone is the Wi-Fi hotspot, the laptop joins it, and the page talks to a small server on the laptop over that local network. No internet service is involved. Standard library only.

1. On the phone, turn on the **hotspot**. Connect the laptop to it.
2. On the laptop, in the folder with `ppg_bp_model.json` (and `ppg_personal.json`, if you want to import your calibration):
   ```
   py -3 ppg_cloud_server.py
   ```
   It prints the address and a 6-digit pairing code, for example `http://192.168.43.20:8765` and `261926`. The code stays the same between runs; `--new-code` makes a new one.
3. **Windows** asks whether Python may accept connections. Allow it, including on **public** networks: a phone hotspot usually counts as public.
4. In the app: **Calibration → Share with your laptop**, enter the address and code, tap **Connect**. Chrome asks to let the page **access devices on your local network**: allow it. If you said no, use ⋮ → Settings → Site settings → Local network access.

**What is shared.** Each day, once it is over, three readings in a row (consecutive clip reading numbers, all good) are picked at random from that day. Every cuff reading you enter is offered too. For each reading, the app sends:
- when it was taken, and the clip's quality checks;
- about 30 pulse-shape numbers and the average shape of one heartbeat (128 numbers);
- the BP estimate, and the cuff value if there is one;
- your name, age, sex, height and weight.

**The recorded waveform never leaves the phone**, and the server refuses any record that looks like one.

With **Share automatically** off (the default), a banner and a badge on the Calibration tab ask first. You choose **Share now**, review the list, or tap **Don't share** on any item. With it on, readings go as soon as they are ready and the laptop is reachable. On the laptop they land in `cloud_data/`:
- `shared_readings.jsonl`: everything, one record per line;
- `shared_readings.csv`: a table, without the beat shapes.

Sending the same reading twice stores it once.

**Model updates.** The app checks the laptop when it opens and every 15 minutes. When the laptop's `ppg_bp_model.json` differs from the installed one, the app **asks** (*Download* / *Not now*). If you never accept, it installs the newest one **by itself once the installed model is 3 months old**. The Model card shows that date. A model made for different features is never installed. The app then says the `.py` files on GitHub need updating. **Load from file** installs `ppg_bp_model.json` from the phone's storage instead.

## 6. What crosses the link

GATT service `8f1d0001-…` with four characteristics (full detail: `device/ppg_ble_node/protocol.h`):

| | Direction | Content |
|---|---|---|
| STATUS | clip → phone, every 2 s | state (asleep / settling / recording), seconds to the next reading, queue, last pulse rate and perfusion, last quality verdict |
| DATA | clip → phone | one **reading** per burst: 96-byte header + 3100 × int16 red + 3100 × int16 IR + CRC-32 ≈ 12.5 kB, cut into packets to fit the link (well under a second once the phone negotiates large packets) |
| CONTROL | phone → clip | measure now, schedule, time, **ACK**, resend, pause/resume, clear, blink |
| INFO | read | JSON: firmware, sensor settings, schedule |

**Nothing is lost when the phone is away.** Readings stay in the clip's queue until the phone confirms one with ACK after checking its CRC; anything unconfirmed is sent again, including after a reconnect. The clip keeps the radio quiet while it records.

**The header** carries what the analysis needs and what the wearer needs: the measured sensor rate (the MAX30102 runs at about 397.7 Hz, not 400 Hz), the settle time already waited, LED currents, DC level, drift, clipped-sample count, perfusion, pulse rate, rhythm regularity, motion score, and a single plain-language verdict ("No finger detected — slide the finger fully into the clip.", "Motion artefact — keep still for the whole 30 s.", …).

## 7. What the clip does to the signal — and what it deliberately does not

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
| **phone app** features vs laptop, same reading | max relative difference 4 × 10⁻¹⁰ (Pyodide numpy 2.4.6 / scipy 1.18.0 vs CPython) |
| **phone app** BP vs laptop | identical: calibration-free 111.492/66.648 on both; calibrated with 10 cuff readings, difference 0.000 mmHg |
| app end to end (`phone/test/test_app.py`) | all 39 checks pass. Covered: old readings migrate; asks before the first model; wrong code reported; cuff → calibrated next reading; laptop import; daily set picked; only features reach the laptop; automatic sharing; *Not now* respected; forced update after 3 months; waveform kept only where needed; reload keeps everything |

## 8. One change in the shared code — re-run `personalize` once

Testing the clip path exposed that going straight from 397.7 Hz to 100 Hz (what the analysis did for wired captures) and going 397.7 → 99.4 Hz on the clip → 100 Hz on the phone gave the same 30 s **different** features: about 4 % on the shape features, mostly second-derivative ones, and up to 10 mmHg on one calibration-free estimate. Both are clean low-pass filters, but the features react to the 40–50 Hz band, which holds only sensor noise.

`core/ppg_model.py` now brings any input near a whole multiple of 100 Hz down by that whole number first, exactly like the clip. Wired captures and clip readings now take **one identical path**, which the table above shows. VitalDB data enters at 100 Hz and is untouched, so **the trained model stays valid**.

Your personal calibration was computed the old way, so `predict-ml` will ask you to rebuild it:

```
py -3 ppg_calib.py personalize ind_data_train --save
```

It takes seconds. Predictions on the earlier test file (127/88 vs cuff 132/83) will shift by a few mmHg. On your capture, the shift on one calibrated estimate was 3 mmHg.

`ppg_calib.py` also now reads clip readings correctly. The clip only records once the signal is steady, so its readings are used whole (header `settle_discarded_s`). Clipping is taken from the clip's own count at 400 Hz (`device_clipped`), because filtering hides it at 100 Hz.

## 8b. No fixed start-trim — only the unsettled part is dropped

Nothing is cut by the clock any more:

- **The clip** starts a reading as soon as its settle test passes (flat baseline for 3 s, about 8 s at the earliest), however long that takes. The *Extra wait* setting is 0 by default.
- **Wired captures** (`ppg_calib.py`: `predict-ml`, `personalize`, `add`/`scan`) drop only the start that is still settling, found in the data. A second counts as steady when its pulse swing is between half and twice the capture's typical swing, and the baseline over the next 5 s drifts less than the quality gate's 8 %/min. The capture is used from the first 3 steady seconds in a row. On your captures that drops nothing from `99989c91…`, the first 5 s of `e52b6163…`, and 11 s of a wrist capture with a rough start. The output line says what happened, e.g. `(steady from the start, nothing dropped)`.
- A reading that later turns unsteady is still caught by the per-reading quality gate, as before.
- `--skip-start N` forces a fixed trim if you ever want one.

## 8c. Shared code made to run on the phone — results unchanged

Three changes, so the phone runs `core/` itself instead of a copy:

- `ppg_calib.windows_from_arrays()`: the 30 s window analysis, taking arrays. The laptop's `_windows()` calls it after loading a file, and the phone calls it with a Bluetooth reading.
- `ppg_model.stiffness_index()`: the one feature that uses your height, in one place, so the phone can update stored readings when you change your height.
- `pandas` is optional: only the command-line tools use it.

`personalize --save` and `predict-ml` give byte-identical output before and after (checked on your captures, a clip reading and a synthetic calibration set).

## 9. Troubleshooting

| Symptom | Likely cause |
|---|---|
| `PPG-BP-xxxx` not in the scan list | antenna not attached; another device already connected; board not powered |
| connects, but no readings | the phone/receiver did not subscribe to DATA; check the clip's Serial Monitor for `reading #` lines |
| "No finger detected" every cycle | finger not fully in; IR DC under 20 000 counts even at the highest LED current |
| "Signal still settling" / "never settled" | clip pressure too high or changing; finger cold; raise *Settle* or relax the hand |
| page says Bluetooth unavailable | not Chrome, or not a secure page (section 4) |
| `predict-ml` says *older signal path* | run `personalize … --save` once (section 8) |
| compile error `BLEDevice.h: No such file or directory` | an older copy of the .ino (rev2 or earlier) on esp32 core 4.x: use rev3 together with `ble_link.h` |
| compile error `ble_link.h: No such file or directory` | `ble_link.h` is not in the same folder as the .ino |
| *Analysis unavailable: … is missing next to index.html* | upload `phone_bridge.py`, `ppg_model.py` and `ppg_calib.py` beside `index.html` (section 4) |
| *Analysis unavailable: could not download Python* | no internet on the first open; it is needed once, then the browser cache has it |
| *Can't reach the laptop* | laptop not on the phone's hotspot; server not running; address mistyped; Windows firewall blocked Python on public networks; Chrome's local-network permission denied (⋮ → Settings → Site settings → Local network access) |
| *Wrong pairing code* | use the code the server printed (stored in `cloud_data/pairing.json`) |
| no BP, only pulse | fill in age, sex, height and weight, and install the model (Calibration tab) |
| *Low confidence: N measurements outside the training data* | the pulse shape is unlike the surgical patients the model learned from; calibrated values are still the ones to trust |

## 10. Next steps

- **Fine-tuning on the laptop** from `cloud_data/shared_readings.jsonl`: the shared cuff readings carry exactly the inputs the model uses, so they can refit the calibration settings or the model for you, and the app picks up the result through its model updates.
- **Offline start:** a service worker would let the page open without any network after the first visit.
- **Power:** light-sleep between readings, then measure battery life.
