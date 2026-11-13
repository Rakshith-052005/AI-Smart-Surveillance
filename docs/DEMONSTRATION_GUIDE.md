# AI Smart Surveillance - Demonstration & Operational Guide

This guide details the exact CLI commands, configurations, and verification procedures for running the smart surveillance system in real time or on recorded video footage.

---

## 1. Environment Activation

Open PowerShell and navigate to the project directory:
```powershell
cd P:\AI-Smart-Surveillance
.\.venv\Scripts\activate
```

Verify GPU acceleration and package integrity:
```powershell
python -c "import torch, ultralytics; print('CUDA Available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

---

## 2. Live Webcam Execution

Launch the full 4-layer multi-modal pipeline on your connected webcam (Camera ID `0`):

```powershell
python inference/unified_surveillance.py --source 0
```

### Interactive Controls during Live Stream:
- Press **`q`** in the video window to quit gracefully.
- The on-screen Head-Up Display (HUD) shows:
  - Real-time FPS
  - Zero-DCE status (`ON (Enhanced)` if frame illumination < 75, else `STANDBY`)
  - Violence detector classification (`NORMAL` vs `VIOLENCE DETECTED`)
  - Bounding boxes:
    - Orange: Detected Persons
    - Green: Unattended Weapon (Benign context)
    - Yellow: Possible Threat (Borderline wrist proximity)
    - Red: Weapon Held Context (Active threat correlation)

---

## 3. Recorded Video Execution

Run the unified surveillance pipeline on pre-recorded CCTV footage:

```powershell
# Run on the 194-frame benchmark surveillance video:
python inference/unified_surveillance.py --source datasets/surveillance_166frames_test.mp4

# Run on a specific fight video clip:
python inference/unified_surveillance.py --source datasets/surveillance_fights/fight/fi056.mp4
```

### Headless & Automated Testing Mode:
For server environments or batch benchmarking without a GUI window:
```powershell
python inference/unified_surveillance.py --source datasets/surveillance_166frames_test.mp4 --headless --test-frames 100
```

---

## 4. Pose-Gated Weapon Detection (Standalone)

To run only the spatial weapon detector and contextual pose-gating module:

```powershell
python inference/pose_gated_detection.py --source 0
```

---

## 5. Automated Verification & Testing Commands

Execute any of the genuine test suites to reproduce our reported benchmarks:

### A. Integrated 194-Frame Continuous Stress Test & VRAM Profiling
```powershell
python scripts/validate_integrated_system.py
```
*Outputs*: End-to-end FPS (~19.8 FPS), latency breakdown, PyTorch tensor memory (~65 MB), caching reserved memory (~102 MB), and memory leak stability verification.

### B. Real CCTV Alerting & Cooldown Verification
```powershell
python scripts/validate_real_alerts.py
```
*Outputs*: Generates real alerts from genuine CCTV fight clips and gun frames, saves snapshot crops to `alerts/snapshots/`, and verifies dual logging.

### C. Zero-DCE Low-Light Enhancement & YOLO Impact
```powershell
python scripts/validate_zero_dce.py
```
*Outputs*: Measures 2.0x–4.0x relative luminance gain, chromaticity distortion, and before/after YOLOv10-N detection comparisons saved in `runs/zero_dce_validation/`.

### D. Violence Model Training & Test Set Evaluation
```powershell
python scripts/train_violence_ssm.py
```
*Outputs*: Evaluates the 46 unseen test videos, reporting 69.57% accuracy, 82.61% recall, 65.52% precision, 73.08% F1, and saves the confusion matrix plot.

---

## 6. Where Alert Records & Snapshots are Stored

When a confirmed threat is triggered, the system automatically records the event:
- **Snapshots**: Saved to [`alerts/snapshots/`](file:///p:/AI-Smart-Surveillance/alerts/snapshots) with filenames formatted as `<threat_type>_<timestamp>.jpg`.
- **JSON Lines Log**: Continuously appended to [`alerts/incidents.json`](file:///p:/AI-Smart-Surveillance/alerts/incidents.json).
- **CSV Spreadsheet**: Continuously appended to [`alerts/incidents.csv`](file:///p:/AI-Smart-Surveillance/alerts/incidents.csv).

---

## 7. Command-Line Options Reference

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--source` | `0` | Camera index (`0`) or path to video file |
| `--weapon-weights` | `training/.../best.pt` | Path to YOLOv10 100-epoch weights |
| `--pose-weights` | `yolov8n-pose.pt` | Path to YOLOv8 pose weights |
| `--zero-dce-weights` | `models/zero_dce/...` | Path to Zero-DCE weights |
| `--violence-weights` | `models/violence/...` | Path to Edge SSM violence weights |
| `--conf` | `0.5` | Weapon detection confidence threshold |
| `--threshold` | `0.35` | Normalized wrist-to-gun distance threshold |
| `--confirm-frames` | `5` | Temporal confirmation frames before alert |
| `--violence-threshold`| `0.60` | Violence classification probability threshold |
| `--low-light-thresh` | `75.0` | Grayscale luminance threshold (0–255) to activate Zero-DCE |
| `--disable-dce` | `False` | Flag to turn off Zero-DCE enhancement |
| `--disable-violence`| `False` | Flag to turn off violence detection |
| `--disable-alerts` | `False` | Flag to silence alarms and skip snapshot writing |
| `--headless` | `False` | Flag to disable OpenCV GUI window |
| `--test-frames` | `0` | Exit after N frames (0 = run indefinitely) |

