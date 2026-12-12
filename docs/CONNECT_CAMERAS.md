# Connecting cameras to collect new training data

Any camera that OpenCV can open by index works: the Viture glasses, a USB webcam, or Orbbec Femto Bolts. You plug it in, find its index, list it in a config file, and record. Every frame is saved with a force reading from the pad, so each recording becomes labelled training data.

```text
camera(s) ──USB──► Mac ──► scripts/v2_collect.py ──► data/<...>/raw/  ──► upload / build dataset ──► train
force pad ──────────┘          (adds a timestamp to every frame and force reading)
```

## 1. Plug in the camera

| Camera | How to connect | Notes |
|---|---|---|
| **Viture glasses** | USB-C to the Mac | Shows up as a normal webcam (UVC). Only one app can hold it at a time, so close other camera apps. |
| **USB webcam** | USB-A / USB-C | Any UVC webcam. No driver needed on macOS. |
| **Orbbec Femto Bolt (×N)** | USB-C each, plus the Sync Hub Pro for multi-camera | Power the Sync Hub **before** opening cameras so the indices stay stable. |
| **iPhone (Continuity Camera)** | Wireless | Gets in the way more than it helps: it grabs low indices. Turn it off on the iPhone (Settings → General → AirPlay & Continuity) or skip its index. |

Network / RTSP cameras are not supported yet. The config only takes an integer index.

**macOS permission (once):** System Settings → Privacy & Security → Camera → turn on Terminal (or iTerm / VS Code). Quit and reopen the app afterwards.

**Several cameras:** USB bandwidth runs out before CPU does. Spread cameras over different USB ports or controllers rather than one hub. If a camera opens but returns black frames, it is usually bandwidth or power.

## 2. Find each camera's index

```bash
source .venv/bin/activate
python scripts/list_cameras.py
```

It prints one line per working index and saves a still from each to `weights/camera_previews/camera_NN.jpg`. Open the previews to see which index is which camera. `BLACK?` means it opened but shows nothing (wrong device, lens cap, or bandwidth).

Indices can change when you replug or reboot. **Re-run this at the start of every session.**

## 3. List the cameras in a config

Copy the config that matches your force source and edit `cameras:`:

| Force source | Start from | `pad.backend` |
|---|---|---|
| MacBook trackpad (grams) | `config/viture_trackpad.yml` | `trackpad` |
| Tekscan pad | `config/multicam_force.yml` | `tekscan` |
| No sensor (pipeline test) | either | `mock` |

```bash
cp config/viture_trackpad.yml config/my_rig.yml
```

```yaml
cameras:
  - id: "0"        # unique; lowest id = camera used for hand tracking in the live preview
    index: 0       # from list_cameras.py
    name: viture
  - id: "1"
    index: 2
    name: desk_left
  - id: "2"
    index: 3
    name: desk_right
```

- `id` is the folder name in the recording (`camera_0/`, `camera_1/`, ...). Keep ids the same across sessions so takes line up.
- Put the camera that sees the fingertips best at `id: "0"`.
- Mount cameras rigidly. If a camera moves between sessions, re-run `scripts/calibrate_pad_markers.py` (Tekscan / ArUco setup only).

## 4. Check the link, then record

```bash
python scripts/v2_collect.py --config config/my_rig.yml --require-cameras 3 --participant p01
```

Set `--require-cameras` to the number of cameras in your config. On start it prints a link table:

```text
  cam id=0 index=0  OK  1920x1080 mean=112.4
  cam id=1 index=2  OK  1280x720  mean=98.1
  cam id=2 index=3  FAIL (black)
LINKED: 2 cameras + pad(trackpad)
```

Fix every `FAIL` before you record (wrong index, permission, cable, bandwidth). The live preview tiles all cameras, with the force map and fingertip dots.

Keys: `1`–`9`, `a`–`e` start a scripted action · `r` custom action · `t` tare pad · `Space` stop take early · `q` quit.

After each take, the check line should end in `OK`: force seen, hand seen, sync ≤ 20 ms, about 20 FPS. If it doesn't, redo the take.

No hardware yet? `python scripts/v2_collect.py --dry-run --participant p01` uses synthetic frames and a mock pad.

## 5. Where the data goes

```text
<paths.raw_root>/<session>/<participant>/<action>/
  camera_0/00000.jpg ...      one folder per camera id
  camera_1/00000.jpg ...
  force/00000.pkl ...         pad reading matched to each frame
  timestamps.json             camera + force timestamps, sync stats
```

`paths.raw_root` comes from your config (`data/trackpad_force/raw` for the trackpad, `data/multicam_force/raw` for Tekscan). All of `data/` is gitignored, so recordings never get committed.

## 6. Turn recordings into training data

**Trackpad / single Viture camera (Phase 1, see `planme.md`):** upload the takes, then train the grams model (Phase 2).

```bash
set -a && source .env && set +a
python scripts/upload_takes.py --raw-root data/trackpad_force/raw
```

**Multi-camera + Tekscan:** build YOLO-pose labels with per-fingertip kPa, check alignment, then train.

```bash
python scripts/build_force_pose_dataset.py --config config/my_rig.yml --split train
python scripts/qc_force_overlay.py --seq data/multicam_force/train/p01/<action> --camera-id 0
yolo pose train data=data/multicam_force/yolo_pose/data.yaml model=yolo11n-pose.pt imgsz=640 epochs=50
```

The build step needs the `train_root` / `val_root` / `yolo_root` / `calibration` paths and the `aruco` / `yolo_pose` sections, so base a multi-camera config on `config/multicam_force.yml`. `--auto-build` in `v2_collect.py` always reads `data/multicam_force/raw`. For any other `raw_root`, run the build command yourself.

Keep different sessions (and different people) in different train / val splits. Never split randomly by frame.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No cameras linked` | Run `list_cameras.py`, fix the indices in your config, check the Camera permission. |
| Camera opens but `FAIL (black)` | Wrong index, lens covered, or USB bandwidth. Try another port or fewer cameras per hub. |
| The Viture index shows the FaceTime / iPhone camera | Turn off Continuity Camera, replug the glasses, re-run `list_cameras.py`. |
| Indices changed since last session | Normal after a replug or reboot. Re-run `list_cameras.py` and update the config. |
| Low FPS with several cameras | Lower resolution at the source, spread cameras across USB controllers, or use `--no-preview`. |
| Sync check fails (> 20 ms) | Keep cameras and pad on the same Mac. Close heavy apps. Fewer cameras per take. |
