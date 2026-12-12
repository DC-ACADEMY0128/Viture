# planme.md — Viture + force sensor → grams from video

**Branch:** `phase1/trackpad-force` (from `V2`)
**Updated:** 2026-11-14
**Old plan** (7 Orbbec cameras + Tekscan pad): [planme_v2_tekscan.md](planme_v2_tekscan.md). Parked until that hardware exists.

## Goal

A physio wearing the Viture Luma Ultra sees a real number while pressing on a patient.

Two tracks, one shared pipeline:

| Track | What gives the number | Accuracy | Use |
|---|---|---|---|
| **A. Measure** | Load-cell probe (algometer), shown in the glasses | Calibrated, clinical-style | Pressure pain threshold (kg/cm²) screening |
| **B. Estimate** | AI model: camera image → grams | Expect ±15–25% | Hands-free estimate when no probe is in hand |

Track B needs real force labels to train on. Those come from the trackpad now, then the FSR / load cell.

## Status

| Piece | State |
|---|---|
| V1 tracker: hand landmarks + PressureVision++ → 0–100% bars | Works (branch `V1.0`) |
| Trackpad force backend, grams (`forcepad/trackpad.py`) | Done, committed |
| 1-camera Viture config (`config/viture_trackpad.yml`) | Done, committed |
| Recorder panel: live grams, trace, peak, REC, V1 fingertip dots, per-take check | Done, not committed, untested on the real camera |
| Supabase project `viture-force` (tables `takes`, `frames`; private bucket `frames`) | Done, upload verified end to end |
| Uploader (`scripts/upload_takes.py`, `supabase/schema.sql`) | Done, not committed |
| Viture camera feed | **Blocked:** index 0 returns no picture, index 1 works but may be the FaceTime camera |
| Real recordings | None yet |
| FSR402 + ESP32-S3, load cell + HX711 | Not ordered / not arrived |

## Phase 1 — Collect labelled data (now)

1. **Fix the camera.** Find which OpenCV index is the Viture and set it in `config/viture_trackpad.yml`.
   → verify: preview shows the glasses' view with fingertip dots on your hand.
2. **Check the trackpad reads grams.**
   `python -m forcepad.trackpad`
   → verify: number rises as you press; compare against the kitchen scale under the laptop.
3. **Record a first session.**
   `python scripts/v2_collect.py --config config/viture_trackpad.yml --require-cameras 1 --participant p01`
   → verify: every take's check line ends in `OK` (force seen, hand seen, sync ≤ 20 ms, ~20 FPS).
4. **Upload.**
   `set -a && source .env && set +a && .venv/bin/python scripts/upload_takes.py`
   → verify: rows appear in Supabase `frames` with `force_g`.

**Target:** ~300 presses = 10 actions × 3 strengths × 10 repeats (~15,000 frames), over at least 3 separate sessions.

**Known limits**
- Trackpad needs bare skin, tops out at a few kg, and force-clicks when pressed hard. Stay below click force or turn off Force Click.
- A rigid trackpad does not look like skin. Good enough to prove the pipeline, not the final training set.
- Supabase free plan: 1 GB storage. Shrink images on upload when it gets close.
- Supabase region is East US. Fine for self-testing; check with supervisor before any patient data.

## Phase 2 — Train the calibration model

1. **Feature extractor** (`scripts/extract_features.py`, to write): for each frame run V1's MediaPipe + PressureVision++ and save ~20–40 numbers (fingertip pressure-map peak / mean / area, contact probability, finger bend, hand size in image).
2. **Train** (`scripts/train_force.py`, to write): scikit-learn `HistGradientBoostingRegressor`, features → `force_g`. Runs on the MacBook in seconds.
3. **Split by session**, never by random frame.
   → verify: report mean absolute error (g) and % of presses within ±15%, against the current V1 bar as baseline.

## Phase 3 — Show grams in the glasses

1. Load the saved model in `viture_tension_tracker.py`; replace `--max-force` / adaptive scaling with predicted grams.
2. → verify: press the trackpad while wearing the glasses; displayed grams track the trackpad reading within the Phase 2 error.

## Phase 4 — Better sensors (when parts arrive)

1. **FSR402 on fingertip + ESP32-S3** (3V3 → FSR → GPIO1, 10 kΩ to GND). Add `forcepad/esp32.py` backend reading serial.
   - Calibrate against the kitchen scale (10 presses, fit a curve).
   - Lets you press real skin (forearm on the scale, then a volunteer). Keep the FSR under a glove in both training and use so the model doesn't learn to look for the sensor.
2. **Load cell 20 kg + HX711 + 1 cm² tip** = algometer probe (Track A).
   - Calibrate with known weights.
   - HUD in the glasses: live kg/cm², rate gauge (target ~1 kg/cm²/s), peak hold, 3 attempts averaged, logged to Supabase.
3. Re-collect Phase 1 data with these sensors and retrain.

## Phase 5 — Validate before calling it accurate

- Track A: compare against a commercial algometer if the physio program has one; test–retest on the same people (ICC).
- Track B: error on people and sessions never seen in training.
- Self and classmates first. Patients need supervisor / ethics approval.

## Not doing yet

- Fine-tuning PressureVision++ itself (needs far more data and a GPU). Only if Phase 2 plateaus.
- 7-camera + Tekscan rig (see old plan).
- On-glasses app. The Mac does the compute; the glasses are camera + display.

## Cheat sheet

```bash
cd /Users/davidcheung/Viture && source .venv/bin/activate
python -m forcepad.trackpad                      # live grams
python scripts/list_cameras.py                   # find the Viture index
python scripts/v2_collect.py --config config/viture_trackpad.yml --require-cameras 1 --participant p01
set -a && source .env && set +a && python scripts/upload_takes.py
```
