# Tekscan + Viture data plan

Step-by-step guide to **set up**, **collect**, **sync**, and **prepare** ground-truth force data so PressureVision++ can be finetuned for accurate per-finger press readings from the Viture glasses camera.

**Goal:** Each training sample is a Viture RGB hand crop paired with a Tekscan pressure map warped into that same image. Without this, the live tracker cannot report true surface Newtons.

**Sensors for this plan:** Tekscan pressure mat (5330-class) + Viture UVC camera only (no Orbbec yet).

---

## 0. What you will produce

```text
data/viture_tekscan/
  raw/<session_id>/                 # as recorded
    camera/00000.jpg ...
    force/00000.pkl ...
    timestamps.json
  train/<participant>/<action>/     # after sync + build
    meta.json
    camera_0/00000.jpg
    force/00000.pkl
  val/<participant>/<action>/
data/pose_estimates/<participant>/<action>.pkl
weights/viture_tekscan_ft.pth       # after finetune
```

---

## 1. Hardware setup

1. Place the **Tekscan pad** on a flat desk, active area facing up.
2. Affix a **rigid frame** around the pad with **ArUco or ChArUco markers** visible from above (all four sides if possible). Markers must not cover the sensing area.
3. Measure once (ruler / calipers):
   - Pad active-area size (width × height in mm)
   - Sensor grid resolution (rows × cols)
   - Marker corner positions relative to the pad rectangle
4. Connect Tekscan to the **same Mac/PC** that will open the Viture camera (shared wall clock = sync basis).
5. Put on the **Viture glasses**, confirm UVC camera works (camera index **0** on your machine).
6. Lighting: indoor, stable, no strong specular glare on the pad. Avoid Continuity/iPhone camera stealing the index.

**Checklist before first record**

| Item | OK? |
|------|-----|
| Tekscan streaming pressure frames | |
| Viture RGB open at index 0 | |
| Markers visible in glasses view when looking at pad | |
| Hands can press pad while markers stay in view | |
| Disk space for ~50–100 GB sessions | |

---

## 2. Software setup

1. Use branch `cursor/viture-tension-tracker-4b6d`.
2. Venv + deps as in [`README.md`](README.md) (PyTorch, OpenCV, MediaPipe, PV2 submodules, `paper_29.pth`).
3. Install Tekscan SDK / driver for your handle (I-Scan / Evolution / vendor Python or CSV export). The repo `tekscan/` adapter should expose:

   ```text
   read_frame() -> (pressure_map: HxW float or int counts, t_ns: int)
   ```

4. Dry-run with the **mock** Tekscan backend first (synthetic blobs) so the recorder path works before the pad is online.
5. Confirm live tracker still runs:

   ```bash
   python viture_tension_tracker.py --device mps --project-glasses
   ```

---

## 3. Marker calibration (once per pad frame)

1. Print/place the ArUco or ChArUco board around the pad.
2. Run `scripts/calibrate_pad_markers.py` (or equivalent):
   - Detect markers in a clear Viture frame of the empty pad
   - Click or auto-fit the **four pad corners** in image space
   - Save `calibration/pad_markers.json` with:
     - marker IDs and 3D/board coordinates
     - pad corner positions in board space
     - pad grid shape (H, W)
     - counts → Newtons / kPa scale factors
3. Verify: overlay of a known pad rectangle lands on the physical pad edges in the preview.

Re-run only if you move markers or change the pad frame. **Do not** rely on a single static click-calib for the whole dataset while wearing glasses — head motion needs **per-frame** marker detection later.

---

## 4. How much data to collect

Targets are for a **useful first finetune**, not a research paper scale.

### Frame budget

| Split | Contact frames | No-contact / distractor frames |
|-------|----------------|--------------------------------|
| Train | **8,000–12,000** | **1,500–2,500** |
| Val   | **2,000–3,000** | **400–600** |
| **Total** | **~10k–15k contact** | **~2k–3k empty** |

At ~15–20 FPS usable after sync drops, that is roughly **12–20 minutes of real contact time**, plus setup and failed takes — plan **2–4 recording sessions**.

### Action checklist (per participant)

Record each action as its **own sequence** (separate folder). Prefer **Left and Right** hands if both will be used live.

| Action name | Takes | Hold | Notes |
|-------------|-------|------|-------|
| `one_finger_thumb_low` | 8–10 | 1.5–2 s | Light tip press only |
| `one_finger_thumb_high` | 8–10 | 1.5–2 s | Firm tip press |
| `one_finger_index_low` | 8–10 | 1.5–2 s | |
| `one_finger_index_high` | 8–10 | 1.5–2 s | |
| `one_finger_middle_low` | 8–10 | 1.5–2 s | |
| `one_finger_middle_high` | 8–10 | 1.5–2 s | |
| `one_finger_ring_low` | 8–10 | 1.5–2 s | |
| `one_finger_ring_high` | 8–10 | 1.5–2 s | |
| `one_finger_pinky_low` | 8–10 | 1.5–2 s | |
| `one_finger_pinky_high` | 8–10 | 1.5–2 s | |
| `multi_finger_grip_low` | 10–12 | 2 s | Natural light grip |
| `multi_finger_grip_high` | 10–12 | 2 s | Strong grip |
| `palm_press` | 6–8 | 2 s | Whole palm / heel |
| `no_contact` | 8–10 | 2–3 s | Hand visible, not touching |

**Variation (required):** between takes, change:

- Viewing angle (still keep markers in frame)
- Distance to pad (~30–60 cm typical)
- Lighting (overhead vs side lamp)
- Finger placement on different pad regions

**Participants:** 1 person is enough for a personal glasses finetune. Prefer **2–3** people if others will wear the same model.

**Train / val split rule:** split by **sequence** (or whole session), never by random frames inside one continuous press (~80% / 20%).

---

## 5. Recording step by step

### Before each session

1. Warm up Tekscan; zero / tare with nothing on the pad.
2. Open Viture camera; confirm index 0 and non-black frames.
3. Put glasses on; look at pad; confirm markers detect in a live preview.
4. Create session id, e.g. `2026-08-10_p01_s01`.
5. Write a short paper log: participant, hand (L/R), action order, failures.

### Per action take

1. Start recorder (`scripts/record_viture_tekscan.py`):

   ```text
   --participant p01
   --action one_finger_index_high
   --camera-index 0
   --out data/viture_tekscan/raw/<session_id>/
   ```

2. Countdown 1 s with hand approaching.
3. Press and **hold 1.5–2 s** (steady force).
4. Release and wait 0.5 s.
5. Stop recording.
6. Immediately spot-check:
   - RGB not black / not Continuity
   - Force map shows a blob under the intended finger
   - Markers visible in most frames

### Session hygiene

- Delete takes where markers are lost for >20% of frames.
- Delete takes where force and RGB clearly disagree (wrong finger, empty pad while pressing).
- Keep raw timestamps — do not overwrite; build synced copies separately.

---

## 6. How sync works

Both streams are recorded on the **same host** with high-resolution timestamps.

```text
Camera frame i  ---- t_cam[i]
Force frame  j  ---- t_force[j]

For each camera frame i:
  find j that minimizes |t_cam[i] - t_force[j]|
  if |dt| > SYNC_TOLERANCE_MS → drop frame
  else pair (jpg_i, force_j)
```

### Recommended sync settings

| Parameter | Value | Why |
|-----------|-------|-----|
| Camera target FPS | 15–30 | Match what you can write to disk |
| Force target FPS | ≥ camera FPS | Prefer denser force stream |
| Sync tolerance | **±15–20 ms** | Drop unpaired frames |
| Clock | Shared `time.time_ns()` on one process (or one machine) | Avoid cross-device NTP for v1 |

### Sync implementation steps

1. Load `timestamps.json` with `camera: [{idx, t_ns}, ...]` and `force: [{idx, t_ns}, ...]`.
2. Nearest-neighbor match camera → force.
3. Write matched pairs into the PV2 sequence layout (next section).
4. Log match rate; **reject the sequence** if match rate &lt; ~90% or median |dt| is large.

Optional later upgrade: hardware trigger / Tekscan sync pulse. Not required for v1 if both USB devices are read in one recorder loop.

---

## 7. Build aligned training sequences

Run `scripts/build_pv2_sequences.py` (or follow this pipeline manually):

1. **Sync** camera and force by timestamps (Section 6).
2. **Detect markers** on each RGB frame → pad quad in pixels.
3. Compute **homography** H that warps pad pressure grid → full camera image (`cv2.getPerspectiveTransform`).
4. Store in `meta.json` per frame (PV2 style):

   ```json
   {
     "camera_ids": ["0"],
     "num_frames": 120,
     "timesteps": [0, 1, "..."],
     "is_weak": false,
     "camera_calibrations": {
       "0": {
         "0": { "homography": [[...]], "imgpts": [[x,y], "..."] }
       }
     }
   }
   ```

5. Save images under `camera_0/00000.jpg` and force under `force/00000.pkl` (document whether pickle is raw counts or kPa; convert using pad pitch + count scale).
6. Run **MediaPipe Hands** offline on each image; save pose pkl so hand crops match live tracker crops (`HAND_CROP_SCALE=1.5`).
7. **QC overlay:** warp force to RGB and blend. Accept only if the pressure blob sits under the contacting fingertip(s).

### Output layout

```text
data/viture_tekscan/train/p01/one_finger_index_high/
  meta.json
  camera_0/00000.jpg
  force/00000.pkl
```

---

## 8. Finetune and plug into the tracker

1. Config: `config/viture_tekscan.yml` — paths to train/val, 448×448, same 9 `FORCE_THRESHOLDS` as PressureVision++.
2. Start from `weights/paper_29.pth`.
3. Finetune (typical first pass): LR ~1e-4, 5–15 epochs, domain loss off (`LAMBDA_DOMAIN=0`).
4. Pick best val checkpoint by contact IoU + force MAE on contact pixels.
5. Save as `weights/viture_tekscan_ft.pth`.
6. Live run uses that checkpoint; pose-proxy only when contact is near zero.

```bash
python viture_tension_tracker.py --weights weights/viture_tekscan_ft.pth --device mps --project-glasses
```

### Pass criteria

- Overlay QC: force under correct fingertip on single-finger val takes
- Offline: per-finger force tracks pad GT (not random)
- Live: flat press moves the **correct** finger bar; `src` is `pv2` / `pv2+pose`, not curl-only; no-contact stays near 0%

---

## 9. End-to-end checklist (short)

1. Mount Tekscan + marker frame; connect Viture.
2. Calibrate markers → `calibration/pad_markers.json`.
3. Record scripted actions to ~**10k–15k** contact frames + empties.
4. Sync by timestamps (±15–20 ms); drop bad pairs.
5. Build PV2 sequences with per-frame H + pose pkl.
6. QC overlays; fix or discard bad sequences.
7. Finetune `paper_29.pth` → `viture_tekscan_ft.pth`.
8. Point live tracker at new weights and validate presses.

---

## 10. Out of scope (for later)

- 7× Orbbec Femto Bolt + Sync Hub multi-view
- EMG / muscle activation labels
- Cross-machine NTP or hardware genlock (nice-to-have after USB sync works)
