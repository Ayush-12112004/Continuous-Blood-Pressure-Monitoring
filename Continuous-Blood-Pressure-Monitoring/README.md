# PPG blood pressure — the three parts

```
 ┌──────────────── CLIP ────────────────┐  Bluetooth LE   ┌──────────── PHONE ─────────────┐  phone hotspot   ┌──────── LAPTOP ("cloud") ────────┐
 │ MAX30102 + XIAO ESP32-S3             │ ──────────────► │ index.html (Chrome, Android)   │  (local Wi-Fi)   │ ppg_cloud_server.py              │
 │ only while a phone is connected:     │ readings: 100 Hz│ Python in the page (Pyodide):  │ ───────────────► │ receives shared readings:        │
 │ sleep 2 min → warm-up 10 s (dropped) │ red+IR + status │ same quality gate, features    │ features only,   │   features + beat shape, cuff    │
 │ → record 20 s; 400→100 Hz, int16,    │                 │ and BP model as the laptop     │ after you agree  │ trains on VitalDB (ppg_train.py) │
 │ quick checks; resend until ACKed     │ ◄────────────── │ BP, pulse, waveform, trend,    │ ◄─────────────── │ serves ppg_bp_model.json and     │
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
| `cloud/` | laptop | `ppg_cloud_server.py` (the phone app's server on the hotspot), `vitaldb_fetch.py`, `ppg_train.py`, `run_pipeline.py/.bat`: data, training, the multi-reading study; `ppg_r2.py`: R² of the saved model on the held-out test patients, overall and per BP range; `bp_model_experiments.ipynb` (with its helper library `bp_exp_lib.py`): downloads VitalDB again and tests model changes one at a time, then a 1D CNN check, a calibration of at most 10 minutes, calibrating at low/middle/high BP, and scoring against the standards (section 8d); `mimic_fetch.py`: adds MIMIC-III ICU patients (section 8f) |
| `bench/` | PC, by USB cable | `ppg_dual_v2.ino` + `ppg_record_v2.py`: the wired 400 Hz recorder used so far. Still useful for lab captures |

Everything also still runs from one flat folder (like `Hellyeah-2`): the scripts look for the shared code beside themselves first, then in `../core`.

### What is in this repository, and what stays on your laptop

The repository holds code and documentation only: no data and nothing personal. `.gitignore` keeps out what the scripts make when they run:

| Kept out | Made by | Why |
|---|---|---|
| `ppg_calibration.csv`, `ppg_profile.json`, `ppg_personal.json`, `personal_report.md`, `cloud_data/`, `ble_readings/`, recordings (`ppg2_*.csv`, `ble_finger_*.csv`) | `ppg_calib.py`, the laptop server, the receivers | **your readings, cuff values and details** |
| `vitaldb_cache/`, `mimic_cache/`, `cloud/exp_cache/`, `*_features_part*.npz` | the fetch scripts, the notebook | several GB; anyone can download them again from VitalDB and PhysioNet |
| `ppg_bp_model*.json` | `ppg_train.py` | large, and made from the data (`git add -f` to publish one anyway) |
| arrays in `cloud/exp_results/` (`*.npz`, `*.joblib`, CNN weights, `oof/`, `old_results_*/`) | the notebook | large; `summary.md` and the CSV tables and figures beside them are kept |

**Set up a laptop:** `py -3 -m pip install -r requirements.txt`. PyTorch is needed only for step 8 of the notebook (section 8d).

**The experiments notebook:** start Jupyter in `cloud/` and open `bp_model_experiments.ipynb`.
- The first run downloads VitalDB into `cloud/exp_cache/` and writes `bp_exp_lib.py` beside the notebook. The copy in the repository is the same file, kept so it can be read on GitHub. To change it, edit the notebook cell.
- Results go to `cloud/exp_results/`; `summary.md` collects every step's tables and decisions.
- Features are tied to the code that made them: they carry a fingerprint of `core/ppg_model.py` + `core/ppg_calib.py`. If either file changes, the notebook recomputes all features from the downloaded cases (no new download, but slow) and moves the earlier results to `exp_results/old_results_<time>/`.
- The notebook results in section 8d were made with the earlier `ppg_model.py`, which read 30 s. The copy here reads 20 s (section 8b), so a fresh run scores the clip's 20 s readings and its numbers will differ.

**The phone page:** GitHub Pages serves `index.html`, `phone_bridge.py`, `ppg_model.py` and `ppg_calib.py` side by side (section 4). They are copies of the files in `phone/` and `core/`, so update them together.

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

**The board LED (GPIO21):** blinking slowly = warm-up (keep still already: the reading follows), **steady = recording, keep still**, fast blinks = "Blink LED" from the phone, a flash every second = sensor not found.

## 2. Flash the firmware

Arduino IDE → Board: **XIAO_ESP32S3**, esp32 core **3.x or 4.x**. It compiles with no warnings against both 3.3.13 and 4.0.0. Core 4.0 replaced the Bluetooth library (`BLEDevice.h` → `BLE.h`), and `ble_link.h` picks the right one automatically.
`Tools → USB CDC On Boot: Enabled`. Optional: `Tools → PSRAM: OPI PSRAM` (queue of 64 readings and readings up to 60 s instead of 6 and 30 s).
No extra libraries. Open `device/ppg_ble_node/ppg_ble_node.ino` (the five files must stay together in that folder) and upload.

Serial Monitor at 115200 should show:

```
=== PPG BLE node ===
fw v3 rev6 2026-11-30  BLE node  red+IR 100 Hz  adc8192
PSRAM no, queue 6 readings, schedule: sleep 120 s, warm-up 10 s, read 20 s
MAX30102 found (SDA GPIO8, SCL GPIO9, part 0x15)
Bluetooth: advertising as PPG-BP-1A2B -- readings start once a phone connects
# phone connected
[23] warm-up 10 s
[33] recording 20 s (after a 10 s warm-up)
[54] reading #1: 2100 samples @ 99.43 Hz, DC 82751, PI 1.28%, HR 70, regularity 0.86, ...
    sampling: ok | longest pause between sensor reads 6 ms (limit 80) | longest I2C poll 1.4 ms |
    I2C errors 0 | samples filled 0 | unrecoverable breaks 0
```

**No lost samples (rev5, rev6).** The sensor's buffer (FIFO) holds only 32 samples, 80 ms at 400 Hz. Rev5 moved the reading of it into its own task, polling every 5 ms. Readings were still rejected ("Samples were lost on the device") because of how a *full* FIFO was handled. A full FIFO has its write pointer equal to its read pointer, which the code took as *empty*. With roll-over on, the chip then kept overwriting its oldest samples, so one delayed poll became a long run of lost and scrambled samples. A failed I²C transfer could also take 50 ms and pop samples from the chip that never arrived. Rev6:

- **Full FIFO recognised.** Roll-over is off, so a full FIFO keeps its oldest 32 samples, and it is detected from the overflow counter and read whole. The signal settings are unchanged.
- **Every lost sample counted, with its position.** That includes samples popped by a failed transfer, found by checking the read pointer on every poll.
- **Short gaps filled.** A counted gap of up to 14 samples (35 ms) is filled by straight-line interpolation, so the timing stays exact and the reading is kept.
- **Only unrecoverable losses reject a reading:** a loss of unknown size, or more than 40 filled samples in one reading.
- **I²C hardened.** Transfers time out after 20 ms instead of 50, the bus restarts after 3 failures in a row, and the FIFO is flushed without ever looking full.
- **Sampler outranks everything on its core.** It runs at priority 18 (Bluetooth is on the other core).

`device/test/fifo_sim.cpp` runs this exact code against a simulated MAX30102 with delayed polls and failed I²C transfers, 600 s per case. In every case, every kept sample is in its right place or flagged; nothing is silently shifted. Each reading prints a *sampling* line on the serial monitor (longest pause, I²C errors, samples filled, breaks), and the app's log shows the pause, filled samples and breaks.

Serial commands: `m` measure now, `p` pause/resume, `s` status, `h` help. **The clip measures only while a phone is connected:** without one the sensor stays off and it just advertises. The first reading starts 5 s after a phone connects, and a reading in progress when the phone drops out is abandoned (the next one starts 5 s after it reconnects). With the phone connected and the clip on a computer's USB port, the serial monitor shows each reading and its *sampling* line.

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
- **Cuff reading:** entered against the latest good clip reading. Take it on the other arm while the clip's LED is lit, or right after; the app warns if that reading is over 15 minutes old.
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
| STATUS | clip → phone, every 2 s | state (asleep / warm-up / recording), seconds to the next reading, queue, last pulse rate and perfusion, last quality verdict |
| DATA | clip → phone | one **reading** per burst: 96-byte header + 2100 × int16 red + 2100 × int16 IR + CRC-32 ≈ 8.5 kB, cut into packets to fit the link (well under a second once the phone negotiates large packets) |
| CONTROL | phone → clip | measure now, schedule, time, **ACK**, resend, pause/resume, clear, blink |
| INFO | read | JSON: firmware, sensor settings, schedule |

**Nothing is lost when the phone is away.** Readings stay in the clip's queue until the phone confirms one with ACK after checking its CRC; anything unconfirmed is sent again, including after a reconnect. The clip keeps the radio quiet while it records.

**The header** carries what the analysis needs and what the wearer needs: the measured sensor rate (the MAX30102 runs at about 397.7 Hz, not 400 Hz), the warm-up already dropped, lost samples and the longest pause in reading the sensor, LED currents, DC level, drift, clipped-sample count, perfusion, pulse rate, rhythm regularity, motion score, and a single plain-language verdict ("No finger detected — slide the finger fully into the clip.", "Motion artefact — keep still for the whole reading.", …).

## 7. What the clip does to the signal — and what it deliberately does not

1. **400 → 100 Hz with exactly scipy's filter** (`resample_poly(x, 1, 4, padtype="line")`: 81-tap Kaiser FIR, signal extended along the line through its first and last samples). The training data was stored at 100 Hz, so this is the first step of the shared signal path, done on the board: four times less to send, nothing changed. It runs as the samples arrive, so the 400 Hz data is never stored.
2. **int16 with a per-reading scale and offset**, the same packing as the VitalDB training windows.
3. **Quick checks** so the wearer hears within a second what to fix. The phone's quality gate (the code the model was trained with) has the final word.

Feature extraction and the model stay on the phone, in the Python code the model was trained with. A C copy of the feature code would be a second signal path, and it would drift.

**Verified on your real capture** (`99989c91…`, 15–46 s), by compiling the firmware's `dsp.h` on a PC and running `device/test/`:

| Check | Result |
|---|---|
| clip's 100 Hz output vs scipy | max difference 0.0005 counts (pulse swing 2,271) |
| packing vs the training data's | ≤ 1 int16 step |
| DC, drift, clipping vs `ppg_calib` | identical |
| features, 20 s clip reading vs raw 400 Hz file | median difference 0.02 %, beat template r = 0.99995 |
| BP estimate, clip reading vs raw file | within 0.3 mmHg (calibration-free 133.0/67.5 vs 133.3/67.2) |
| phone page decode vs Python decoder | ≤ 0.0005 counts; corrupted reading rejected; ACK sent; survives reload |
| **phone app** features vs laptop, same reading | max relative difference 4 × 10⁻¹⁰ (Pyodide numpy 2.4.6 / scipy 1.18.0 vs CPython) |
| **phone app** BP vs laptop | identical: calibration-free 133.379/73.363 on both (20 s reading); calibrated with 10 cuff readings, difference 0.000 mmHg |
| FIFO reading (`device/test/fifo_sim.cpp`) | against a simulated sensor with delayed polls (60–300 ms) and failed I²C transfers (0.5–2 %): every kept sample in place or flagged; losses up to 14 samples filled exactly |
| app end to end (`phone/test/test_app.py`) | all 41 checks pass. Covered: old readings migrate; asks before the first model; wrong code reported; cuff → calibrated next reading; laptop import; daily set picked; only features reach the laptop; automatic sharing; *Not now* respected; forced update after 3 months; waveform kept only where needed; readings analysed by an older rule are redone; lost samples explained with the clip's pause; reload keeps everything |
| app start-up (`phone/test/test_loading.py`) | all 12 checks pass: a missing `.py` file is reported in under a second, before Python downloads; Python comes from the next CDN host when one is blocked; a model downloaded while Python loads is saved and loaded later; download progress is shown |

## 8. One change in the shared code — re-run `personalize` once

Testing the clip path exposed that going straight from 397.7 Hz to 100 Hz (what the analysis did for wired captures) and going 397.7 → 99.4 Hz on the clip → 100 Hz on the phone gave the same 30 s **different** features: about 4 % on the shape features, mostly second-derivative ones, and up to 10 mmHg on one calibration-free estimate. Both are clean low-pass filters, but the features react to the 40–50 Hz band, which holds only sensor noise.

`core/ppg_model.py` now brings any input near a whole multiple of 100 Hz down by that whole number first, exactly like the clip. Wired captures and clip readings now take **one identical path**, which the table above shows. VitalDB data enters at 100 Hz and is untouched, so **the trained model stays valid**.

Your personal calibration was computed the old way, so `predict-ml` will ask you to rebuild it:

```
py -3 ppg_calib.py personalize ind_data_train --save
```

It takes seconds. Predictions on the earlier test file (127/88 vs cuff 132/83) will shift by a few mmHg. On your capture, the shift on one calibrated estimate was 3 mmHg.

`ppg_calib.py` also now reads clip readings correctly. The clip drops its warm-up itself, so its readings are used whole (header `settle_discarded_s`). Clipping is taken from the clip's own count at 400 Hz (`device_clipped`), because filtering hides it at 100 Hz.

## 8b. Every reading: 10 s dropped, 20 s used

Each reading is a 30 s window: the first 10 s are dropped and the last 20 s are analysed. There is no settling test any more: the rule is fixed and the same everywhere.

- **The clip** wakes the sensor and runs a 10 s warm-up. The LED current adjusts, and the samples are thrown away. Then it records 20 s (plus 1 s margin) and sends only that, so it doesn't wait for the signal to look steady. A reading whose start is still unsteady is caught by the quality gate instead (drift, consistency). The warm-up can be changed (5–60 s) under *Clip controls* in the app.
- **Wired captures** (`ppg_calib.py`: `predict-ml`, `personalize`, `add`/`scan`) drop their first 10 s, then are cut into consecutive 20 s readings. `--skip-start N` changes the 10 s.
- **The quality gate** asks for 13 clean beats in a 20 s reading: the same 20-in-30 s rule the model was trained with, in proportion. Everything else is unchanged.
- **On your captures:** finger `99989c91…` gives 5 good 20 s readings (it gave 4 good 30 s ones). The spread of the calibration-free SBP across them was 3.2 mmHg, against 6.2. Finger `e52b6163…` gives 2 good readings instead of 1. The wrist captures are rejected either way.

**Re-run `personalize --save`** on the laptop: calibration files made with the previous rule are refused, by both `predict-ml` and the app's *Import from laptop*. On the phone, readings whose waveform was kept (the latest ones and your cuff readings) are re-analysed with the new rule by themselves.

**The model was trained on 30 s windows.** A 20 s reading gives the same features, averaged over about 22 beats instead of 33, so each estimate is somewhat noisier than the model's stated ranges assume. To make training match exactly, run `vitaldb_fetch.py --win 20` and retrain. That needs the VitalDB download again, so it is a longer job on the laptop.

## 8c. Shared code made to run on the phone — results unchanged

Three changes, so the phone runs `core/` itself instead of a copy:

- `ppg_calib.windows_from_arrays()`: the per-reading analysis, taking arrays. The laptop's `_windows()` calls it after loading a file, and the phone calls it with a Bluetooth reading.
- `ppg_model.stiffness_index()`: the one feature that uses your height, in one place, so the phone can update stored readings when you change your height.
- `pandas` is optional: only the command-line tools use it.

`personalize --save` and `predict-ml` give byte-identical output before and after (checked on your captures, a clip reading and a synthetic calibration set).

## 8d. Calibration-free model 2.7 — chosen by experiment

`bp_model_experiments.ipynb` tested, by cross-validation on 1,000 training patients, what improves the existing models. Each winner was then scored **once** on the 400 held-out test patients (30 s readings):

| Model | SBP / DBP MAE (mmHg) | R² | % of the mean predictor's error |
|---|---|---|---|
| shipped before (trees, tail-weighted α = 1) | 15.76 / 9.68 | −0.03 / −0.04 | 99.7 / 101.3 |
| same trees, α = 0 | 13.85 / 8.45 | 0.22 / 0.21 | 87.7 / 88.4 |
| tuned trees | 13.56 / 8.29 | 0.25 / 0.24 | 85.8 / 86.7 |
| 5 averaged networks | 13.31 / 8.21 | 0.27 / 0.25 | 84.2 / 85.9 |
| **blend: 0.4 × trees + 0.6 × networks** | **13.26 / 8.13** | **0.28 / 0.27** | **83.9 / 85.0** |

`ppg_train.py` 2.7.0 now does this by default:

- **Objective `average`** (the default). It picks the lowest overall error, so the tail-weighted models are no longer chosen. `--objective balanced` still exists. The experiments showed α above 1 is worse on every measure.
- **Calibration-free trees:**
  - absolute-error loss;
  - learning rate 0.03, 600 trees of up to 63 leaves, at least 20 windows per leaf;
  - inputs: 24 PCs of the beat template plus 8 PCs each of its 1st and 2nd derivative, instead of 8 template PCs.
- **Networks:** 5 trained from different random starts and averaged (`--nn-seeds`, default 5; 1 = as before).
- **New candidate `blend`:** w × trees + (1 − w) × networks, with w chosen per target on the training patients' cross-validated predictions.
- **Unchanged:** the tracking (delta) models, the detectors and everything calibrated. They keep their 8-PC inputs.

What did **not** help:

- more windows per case;
- dropping windows whose PPG does not follow the arterial pulse;
- beat-to-beat features;
- dropping HRV or demographics;
- wider or more regularised networks.

Step 6 of the notebook tests switching, reading by reading, between the unweighted model and a tail-weighted (balanced) one, and whether a higher α helps the balanced partner.

The window length (20 s vs 30 s) is still untested: your copy of `ppg_model.py` read 30 s. The notebook tests it when run with these files.

**To use it:**

1. Retrain on the laptop with the same feature files: `py -3 ppg_train.py vitaldb_features_part*.npz`. This takes several times longer than before (5 networks per fold). The model file is about twice as large: network weights and leaf values are now stored to 7 significant digits, and the first network is no longer stored twice.
2. Copy the new `core/ppg_model.py` next to `index.html` (and push it), so the phone runs the blend.

Model files are readable both ways:

- An **old** model file gives exactly the same numbers with the new `ppg_model.py`.
- A **new** model file still works with the old `ppg_model.py`, but that copy uses only the first network for calibration-free estimates. The calibrated estimates are the same.

**Calibrating on your own cuff readings** works as before in the app. Retraining with the default objective changes which calibrated method is saved:

- **Before:** the stacked model, chosen under `balanced`. On the current model's test patients it gave 12.34 / 7.22 mmHg.
- **After:** the plain tracker (`delta`) should win. On the same patients it gave 12.05 / 6.57 mmHg.

Step 7 of the notebook tests how to make calibration better:

- the cuff values as inputs of the tracker;
- a tuned tracker;
- more training pairs;
- mixing with the offset method;
- three cuff readings instead of one.

Step 8 of the notebook checks whether a small 1D CNN on the 128-point average beat finds anything the trees and the MLP miss. It also shows how the average beat differs between BP ranges, whether the high-BP beat is just an older beat, and where in the beat the CNN looks. It needs PyTorch (CPU): `py -3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu`. Nothing from it goes into the app unless it shows a real gain on the test patients.

Step 9 tests a calibration a person could do at home, in at most 10 minutes. It compares one reading with 5- and 10-minute sessions in which the clip records the whole time and 1–5 cuff readings are taken. Each design is scored with an exact cuff and with a home cuff's error (SD 6 / 4 mmHg), and also with a tracker trained to expect that error. It also compares ways to decide when to ask for a new calibration (never, on a fixed schedule, when the waveform has drifted, when the estimate has moved far) at the same number of cuff sessions. And it runs two quick checks on the extremes: missing notch features, and possible errors in the arterial line itself.

Step 10 tests whether calibrating at a low, a middle and a high BP helps more than calibrating at one level. Every design uses 3 cuff readings and is scored on the same readings. The designs are: one level (a 5-minute session), spread in time, 3 levels within 15 minutes, and 3 levels over the whole recording (the most the idea can give). Each design is combined in four ways: averaged, weighted by waveform similarity, with a personal line from the calibration-free estimate to the cuff values, or with both.

Step 11 groups patients by how widely their SBP swung during the recording (10th to 90th centile). Within each group it compares 3 cuff readings at one level with readings at the patient's low/middle/high: the 10th/50th/90th centile, the 5th/50th/95th centile, and the lowest/middle/highest reading. Settings are chosen per group on the training patients and used once on the test patients.
Step 11 also scores its test predictions the way the standards do: mean error and SD, AAMI/ISO 81060-2 criteria 1 and 2, BHS and IEEE 1708-2014 grades, and the ISO 81060-3 accuracy limits. It does this for all readings and for readings within 10 mmHg of the calibration, which resembles a resting validation study.

**What steps 8–11 found.** These are SBP / DBP MAE in mmHg on the held-out test patients (30 s readings), unless marked CV. "Home cuff" means the cuff readings carry a simulated error of SD 6 / 4 mmHg; the truth is still the arterial line. Each step scores its own eligible patients, so compare numbers within a step.

- **Step 8, CNN: no real gain, not adopted.**
  - The best CNN scored 13.72 / 8.25 in CV, against 13.56 / 8.14 for the blend. Adding it to the blend gave 13.17 / 8.10 on test, against 13.26 / 8.13.
  - The beat difference between high and normal BP correlates 0.85–0.95 with the difference between old and young patients. The waveform mostly reads arterial stiffness.
- **Step 9, a calibration of at most 10 minutes (home cuff):**
  - 1 cuff reading gave 11.31 / 6.42; 3 cuffs in 5 minutes 10.46 / 5.73; 5 cuffs in 10 minutes 10.15 / 5.58.
  - Averaging the clip over the session, and training the tracker on noisy cuff values, did not help.
  - Recalibration (CV, SBP): never 10.17, every 30 minutes 8.99. Asking only when the waveform drifted or the estimate moved did no better than a fixed schedule with the same number of cuff sessions.
  - Missing notch features do not explain the extreme errors: they were missing in 81–88% of readings in every BP range.
- **Step 10, 3 cuff readings at different levels (home cuff):** one level gave 10.83 / 6.11; 3 levels within 15 minutes 10.47 / 5.92; spread in time 9.75 / 5.48; the 10th/50th/90th centile of the whole recording 9.51 / 5.51.
- **Step 11, by how widely SBP swings (home cuff, 321 test patients):**
  - 10th/50th/90th centile calibration gave 8.40 / 4.92, against 9.65 / 5.57 at one level. Lowest/middle/highest did worse (8.76 / 5.29).
  - The gain grows with the swing: 0.6, 0.9, 1.6 and 1.8 mmHg SBP (CV), from the narrowest band to the widest.
- **Against the standards** (step 11, 10th/50th/90th, home cuff):
  - Mean ± SD over all readings: SBP 0.1 ± 10.9, DBP 0.2 ± 6.4 mmHg. Within 10 mmHg of the calibration: SBP 0.3 ± 8.3, DBP 0.4 ± 5.3.
  - **DBP** meets AAMI/ISO 81060-2 (criteria 1 and 2), the ISO 81060-3 accuracy limits and BHS grade A.
  - **SBP** is just outside criterion 1 at rest (SD 8.3 against 8) and outside ISO 81060-3 across BP changes (SD 10.9 against 10).
  - This is a best case: the low/middle/high readings were picked knowing the whole recording, from hospital PPG with an arterial reference. It is not a device validation.

## 8e. Calibrating for the best accuracy

These points come from the current model's held-out VitalDB test patients. They are surgical patients over minutes to hours, not days at home, so the time scales will differ.

- **Take the cuff reading at rest**, seated, after 5 minutes, as for any cuff measurement. Calibrating at an unsteady moment hurt badly: using each patient's first reading (induction of anaesthesia) instead of a middle one raised the calibrated SBP error from 13.0 to 18.4 mmHg.
- **Enter more than one cuff reading**, at different times, and ideally at different BP levels. With three readings spread out, SBP / DBP error fell from 13.4 / 7.4 to 11.7 / 6.3 mmHg. The app already combines up to three (Calibration tab).
- **Recalibrate regularly.** Error grows with time since the cuff reading: SBP 9.7 mmHg in the first 30 minutes, 12.7 up to 90 minutes, 15.1 after that. At home the drift is slower, but its rate is unknown until you collect paired cuff readings over weeks. The shared readings on the laptop are the way to measure it.
- **Small changes are the weak spot.** When BP had moved less than 10 mmHg since the cuff reading, the cuff value alone (4.8 mmHg) beat the model (7.1). The dead zone in the app partly handles this (6.6).
- **Large changes are underestimated.** For changes of 20 mmHg or more the model cut the error from 33.1 (cuff value alone) to 21.5 mmHg, but it predicts changes that are too small: the real change was about 1.35 times the predicted one (median over patients, from two-reading fits).

## 8f. Version 2.8 — history inputs, the better calibration, and ICU data

Three changes, all aimed at the high and low readings.

**1. Hypertension and diabetes history are model inputs.**

- **Phone:** two optional questions on the Calibration tab (*Diagnosed with high blood pressure?*, *Diagnosed with diabetes?*: Yes / No / Not sure). Taking blood-pressure tablets counts as yes. "Not sure" is passed as unknown, which the models handle.
- **VitalDB:** the answers come from its clinical table (`preop_htn`, `preop_dm`). Your existing `vitaldb_features_part*.npz` already contain them (`case_preop_htn`, `case_preop_dm`), so **no new download is needed**.
- **Laptop tool:** `ppg_calib.py profile --htn yes --dm no`.
- `--no-history` trains without them, to compare.

**2. The winning calibration from the notebook (step 7) is now the default.** On the 400 test patients it gave SBP / DBP 10.40 / 5.76 mmHg with one cuff reading, against 12.13 / 6.71 for the tracker as it was:

- the tracker also sees the cuff values (SBP, DBP, MAP) of the calibration reading;
- tuned tracker trees (absolute-error loss, 600 trees of up to 63 leaves);
- 15 reference windows per patient for its training pairs, bounded at 400,000 pairs (`--delta-pairs`) so training time stays reasonable;
- a new calibrated method, `mix`: the average of the tracker and the offset method. It is chosen by cross-validation like the others.

The phone already stores the cuff values, so nothing changes in how you calibrate.

**3. A second data source: MIMIC-III ICU patients (`cloud/mimic_fetch.py`).**

The MIMIC-III Waveform Database Matched Subset (PhysioNet, open access, ODbL licence) has fingertip pulse-oximeter PPG with an arterial line from ICU patients, who have far more high and low BP than surgical patients. The script cuts, labels and featurises it with `vitaldb_fetch.py`'s own functions and writes `mimic_features_part*.npz` in the same format.

```
py -3 -m pip install -U wfdb
py -3 mimic_fetch.py --subjects 300                 # a first batch; resumes
py -3 mimic_fetch.py --subjects 1500                # more later
py -3 ppg_train.py vitaldb_features_part*.npz mimic_features_part*.npz
```

- **Downloads:** only the 30 s windows used (a window every 3 minutes, up to 60 per patient), not the multi-day recordings.
- **Test patients:** about 15 % of MIMIC patients are held out, chosen by a hash of their id so the choice never changes.
- **Age, sex and history:** these are in the separate MIMIC-III Clinical Database, which is free but needs PhysioNet **credentialed access** (an account, a short online course and a data use agreement). With it, pass the folder holding `PATIENTS.csv.gz`, `ADMISSIONS.csv.gz` and `DIAGNOSES_ICD.csv.gz`:
  - `py -3 mimic_fetch.py --subjects 1500 --clinical-dir <folder>`
  - Patients then get age, sex, hypertension (ICD-9 401–405) and diabetes (ICD-9 250), and children are excluded by age.
  - Without it, those inputs stay unknown for MIMIC patients. Neonates, since the database also covers a neonatal ICU, are screened out by vital signs (median heart rate above 125 with median SBP below 80). That rule is good but not perfect.
- **`--extremes-only`:** keeps only patients with at least one window of SBP < 90 or ≥ 140, or DBP < 50 or ≥ 90.

**How training uses two sources**

- **Training** uses every source's training patients.
- **The main held-out test** (every table in the report) stays the **VitalDB** test patients, so results remain comparable with earlier models. `--test-source` changes this.
- **MIMIC test patients** get their own section at the end of the report, with errors by BP range.
- **R²:** `ppg_r2.py ... --source mimic3` scores them.
- **To compare:** run once with `--sources vitaldb` and once with both, then look at the VitalDB test table and its by-range errors.
- **Without demographics, MIMIC patients differ from VitalDB ones in two ways:** the patients themselves, and their missing inputs. The models can partly learn "missing age = ICU patient", which limits how much of their extreme-BP information reaches a phone user who has entered their age. The clinical tables remove that problem.

**Other changes in 2.8**

- **Tail-weighted variants are off by default** (`--tail-sweep` turns them on; `--objective balanced` still does). The experiments showed they never win on overall error, and with the heavier tracker they cost a lot of time.
- **Model files are format `ppg-bp-model/2`.** An older `ppg_model.py` on the phone refuses them with a clear message instead of feeding them the wrong inputs. **Upload the new `ppg_model.py` (and `index.html`) next to the new model.** The new `ppg_model.py` still reads every older model file exactly as before.

## 9. Troubleshooting

| Symptom | Likely cause |
|---|---|
| `PPG-BP-xxxx` not in the scan list | antenna not attached; another device already connected; board not powered |
| connects, but no readings | the phone/receiver did not subscribe to DATA; check the clip's Serial Monitor for `reading #` lines |
| "No finger detected" every cycle | finger not fully in; IR DC under 20 000 counts even at the highest LED current |
| "Signal still settling" (drift) or "Beats are inconsistent" often | the start of the reading still moving: keep the hand still from the first blink, relax the clip pressure, warm the finger, or raise the warm-up under *Clip controls* |
| no readings arrive | the clip measures only while connected: check the app shows the clip as connected |
| "Samples were lost on the device" | flash rev6. If it still happens, open the serial monitor: the *sampling* line under each reading gives the longest pause, I²C errors, filled samples and breaks. Many I²C errors point to the wiring (loose jumpers, long wires, a second I²C device) |
| page says Bluetooth unavailable | not Chrome, or not a secure page (section 4) |
| `predict-ml` says *older signal path* | run `personalize … --save` once (section 8) |
| compile error `BLEDevice.h: No such file or directory` | an older copy of the .ino (rev2 or earlier) on esp32 core 4.x: use rev3 or later together with `ble_link.h` |
| compile error `ble_link.h: No such file or directory` | `ble_link.h` is not in the same folder as the .ino |
| *Analysis unavailable: … is missing next to index.html* | upload `phone_bridge.py`, `ppg_model.py` and `ppg_calib.py` beside `index.html` (section 4) |
| *Analysis unavailable: could not download Python* | no internet on the first open; it is needed once, then the browser cache has it |
| *Can't reach the laptop* | laptop not on the phone's hotspot; server not running; address mistyped; Windows firewall blocked Python on public networks; Chrome's local-network permission denied (⋮ → Settings → Site settings → Local network access) |
| *Wrong pairing code* | use the code the server printed (stored in `cloud_data/pairing.json`) |
| no BP, only pulse | fill in age, sex, height and weight, and install the model (Calibration tab) |
| *Low confidence: N measurements outside the training data* | the pulse shape is unlike the surgical patients the model learned from; calibrated values are still the ones to trust |

## 10. Next steps

- **Retrain on 20 s windows** (`vitaldb_fetch.py --win 20`, then `ppg_train.py`), so the model matches the readings exactly. `bp_model_experiments.ipynb` (experiment 1) measures whether it helps first.
- **Fine-tuning on the laptop** from `cloud_data/shared_readings.jsonl`: the shared cuff readings carry exactly the inputs the model uses, so they can refit the calibration settings or the model for you, and the app picks up the result through its model updates.
- **Offline start:** a service worker would let the page open without any network after the first visit.
- **Power:** light-sleep between readings, then measure battery life.
