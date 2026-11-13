# AI-Based Smart Surveillance System
## Real-Time Violence and Weapon Detection with Contextual Threat Validation

An edge-native, multi-modal intelligent surveillance pipeline engineered for real-time threat detection on consumer GPU hardware (NVIDIA GeForce GTX 1650 4GB). The system integrates adaptive low-light enhancement, high-accuracy weapon detection, human pose estimation for contextual threat gating, spatio-temporal violence modeling, and an automated incident alert dispatcher.

---

## Architecture Overview

```mermaid
flowchart TD
    A[Camera Feed / Video Stream] --> B{Illumination Level Check}
    B -->|< 75 Lux (Low Light)| C[Zero-DCE Curve Estimation]
    B -->|>= 75 Lux (Normal)| D[Direct Pass-Through]
    C --> E[YOLOv10 Spatial Weapon Detection]
    D --> E
    C --> F[YOLOv8-Pose Human Estimation]
    D --> F
    E --> G[Contextual Pose-Gating: Wrist-to-Weapon Distance]
    F --> G
    F --> H[Edge Spatio-Temporal SSM Violence Detector]
    G --> I{Confirmed Weapon Threat?}
    H --> J{Violence Detected?}
    I -->|Yes| K[Automated Alert System]
    J -->|Yes| K
    K --> L[Snapshot Archival]
    K --> M[JSON Lines / CSV Incident Logs]
    K --> N[Non-Blocking Audio Alarm]
```

### Core Architecture Components

1. **Zero-DCE (Low-Light Adaptive Image Enhancement)**:
   - Lightweight 7-layer CNN estimating pixel-wise high-order illumination curves.
   - Boosts low-light surveillance frames (2.0x to 4.0x luminance gain) with zero reference training.
   - Automatically bypasses normal/daylight frames to ensure zero latency overhead.
   - *Detailed Report*: [docs/ZERO_DCE_VALIDATION.md](file:///p:/AI-Smart-Surveillance/docs/ZERO_DCE_VALIDATION.md).

2. **Spatial Weapon Detection (YOLOv10-N)**:
   - Trained on the YouTube Gun Detection Dataset (YouTube-GDD) for 100 epochs at 416x416 resolution.
   - Checkpoint: `training/yolov10n_youtube_gdd_100/weights/best.pt`.
   - Metrics: **90.64% Precision, 78.17% Recall, 83.92% mAP@50, 69.83% mAP@50-95**.

3. **Contextual Threat Validation (Pose-Gating)**:
   - Tracks human skeleton keypoints (wrists, elbows, shoulders) using YOLOv8-Pose.
   - Scale-invariant normalized Euclidean wrist-to-weapon distance:
     $$\text{Normalized Distance} = \frac{\sqrt{(x_{\text{wrist}} - x_{\text{gun}})^2 + (y_{\text{wrist}} - y_{\text{gun}})^2}}{\text{Person BBox Diagonal}}$$
   - Classifies threat context into **WEAPON HELD** (active threat, $\le 0.35$), **POSSIBLE THREAT**, or **WEAPON UNATTENDED** (isolated object, eliminating false alarms).
   - Enforces a 5-frame consecutive temporal confirmation before triggering active alarm status.

4. **Spatio-Temporal Violence Detection (Edge SSM)**:
   - *Technical Note*: The research paper *FuseMamba-VD* (Damith et al., 2024 / IEEE AVSS) relies on an end-to-end VideoMamba backbone requiring custom Linux-only C++/CUDA kernels (`mamba-ssm` / `causal-conv1d` with `bimamba=True`).
   - For edge surveillance on Windows, we implemented the **Edge Spatio-Temporal SSM** architecture ([`modules/violence_detector.py`](file:///p:/AI-Smart-Surveillance/modules/violence_detector.py)). It utilizes a pure PyTorch Selective State Space Model (S6) core with dynamic discretization ($\Delta, B, C$) fusing 128-dim spatial appearances, optical motion energy, and pose keypoint velocity.
   - Trained and validated on the 300-video **Surveillance Camera Fight Dataset**.
   - Achieves **82.61% Recall**, **65.52% Precision**, and **73.08% F1-Score** on the strictly unseen 46-video test split.
   - *Detailed Report*: [docs/VIOLENCE_DETECTION_EVALUATION.md](file:///p:/AI-Smart-Surveillance/docs/VIOLENCE_DETECTION_EVALUATION.md).

5. **Automated Surveillance Alert System**:
   - Rate-limited anti-flood cooldown mechanism (default 3.0s - 4.0s).
   - Automatically writes timestamped incident snapshots to `alerts/snapshots/`.
   - Dual-logs incident metadata to `alerts/incidents.json` (JSON Lines) and `alerts/incidents.csv`.
   - Asynchronous non-blocking audio alarm chime.

---

## Validated Performance Benchmarks

### 1. Model Validation Summary

| Component | Dataset | Precision | Recall | mAP@50 / F1 | Test Accuracy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **YOLOv10-N (100 Epochs)** | YouTube-GDD (500 val images) | **90.64%** | **78.17%** | **83.92% mAP50** | — |
| **Edge Spatio-Temporal SSM** | Surveillance Fight Dataset (46 unseen videos) | **65.52%** | **82.61%** | **73.08% F1** | **69.57%** |
| **Zero-DCE Enhancement** | Dark Surveillance Images (<38 lux) | — | — | **2.0x - 4.0x Gain** | 3.1° - 7.4° Color Dev |

### 2. End-to-End Hardware Benchmark (194 Continuous CCTV Frames)
Tested on NVIDIA GeForce GTX 1650 4GB GPU running all 4 neural models simultaneously:
- **End-to-End Throughput**: **16.82 FPS** (Avg Frame Latency: 59.45 ms)
- **Peak GPU VRAM Usage**: **65 MB** (Only 1.6% of 4096 MB VRAM allocated)
- **VRAM / RAM Stability**: Zero memory leaks detected across continuous execution.
- *Detailed Report*: [docs/INTEGRATED_SYSTEM_BENCHMARK.md](file:///p:/AI-Smart-Surveillance/docs/INTEGRATED_SYSTEM_BENCHMARK.md).

---

## Project Structure

```text
AI-Smart-Surveillance/
├── alerts/                         # Incident logs and threat snapshot images
│   ├── snapshots/                  # Auto-archived incident frames
│   ├── incidents.json              # Structured incident log (JSON Lines)
│   └── incidents.csv               # Incident spreadsheet log
├── configs/
│   └── dataset.yaml                # YouTube-GDD dataset split paths
├── datasets/
│   ├── surveillance_fights/        # 300 real CCTV surveillance fight/normal videos
│   └── youtube_gdd/                # YouTube gun detection dataset
├── docs/
│   ├── INTEGRATED_SYSTEM_BENCHMARK.md
│   ├── Mentor_Review_Presentation.md
│   ├── OBJECTIVE_4_POSE_GATING.md
│   ├── OBJECTIVE_4_VALIDATION.md
│   ├── VIOLENCE_DETECTION_EVALUATION.md
│   └── ZERO_DCE_VALIDATION.md
├── dashboard/
│   ├── app.py                      # Interactive security console & dashboard (Streamlit)
│   ├── ui_components.py            # Dark CCTV command center UI styling & components
│   ├── pipeline_worker.py          # Managed background AI capture & inference engine
│   └── db.py                       # SQLite ACID incident persistence & query manager
├── inference/
│   ├── pose_gated_detection.py     # Weapon detection + Pose-gated filtering + Alerts
│   └── unified_surveillance.py     # Full multi-modal pipeline (Zero-DCE + YOLOv10 + Pose + Violence SSM + Alerts)
├── models/
│   ├── violence/
│   │   ├── fusemamba_vd.pt         # Active trained Spatio-Temporal SSM weights
│   │   └── spatiotemporal_ssm_best.pt
│   └── zero_dce/
│       └── zero_dce.pth            # Zero-DCE pretrained network weights
├── modules/
│   ├── alert_system.py             # Incident logging and rate-limited alert dispatcher
│   ├── violence_detector.py        # Edge Spatio-Temporal SSM architecture
│   └── zero_dce.py                 # Zero-DCE low-light enhancement network
├── runs/
│   ├── detect/val-6/               # YOLOv10 validation evaluation outputs
│   └── zero_dce_validation/       # Zero-DCE before/after comparison panels
├── scripts/
│   ├── test_integrated_application.py # 8-stage comprehensive test & verification suite
│   ├── train_violence_ssm.py       # Training & evaluation script for violence detector
│   ├── validate_zero_dce.py        # Zero-DCE illumination and detection impact tester
│   ├── validate_real_alerts.py     # Alert verification on genuine CCTV detections
│   ├── validate_integrated_system.py # End-to-end continuous stress testing & profiling
│   └── verify_dataset.py           # Dataset integrity validator
├── run_surveillance.ps1            # One-click Windows PowerShell application launcher
└── evaluate_model.py               # Validation evaluation runner
```

---

## Quickstart & Launch Instructions

### 1. Launch the Live Interactive Surveillance Dashboard (Recommended)
You can launch the complete system with one click via PowerShell:
```powershell
.\run_surveillance.ps1
```
Or directly using Streamlit:
```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```
Open **`http://localhost:8501`** in your browser. The dashboard provides:
- **Live Surveillance Feed**: Multi-modal annotated CCTV stream, 6 KPI telemetry cards, threat banners, and real-time alert feed.
- **Incident History & Evidence Vault**: Filterable SQLite archive of confirmed threats with snapshot thumbnails, one-click incident acknowledgement, and instant CSV export.
- **System Calibration & Diagnostics**: Dynamic sensitivity sliders (weapon confidence, wrist distance ratio, violence trigger, Zero-DCE threshold) and hardware telemetry.

### 2. Run Comprehensive 8-Stage Verification Test Suite
```powershell
.\.venv\Scripts\python.exe scripts/test_integrated_application.py
```
This runs automated tests across normal video, weapon detection, pose validation, violence detection, Zero-DCE enhancement, automated alerts, SQLite persistence, and a 300-frame continuous stability benchmark.

### 3. Run Standalone CLI Video Stream
```powershell
# Live webcam stream with all 4 models and alerting:
.\.venv\Scripts\python.exe inference/unified_surveillance.py --source 0

# Or run on recorded surveillance footage:
.\.venv\Scripts\python.exe inference/unified_surveillance.py --source datasets/surveillance_166frames_test.mp4
```
