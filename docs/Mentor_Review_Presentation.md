---
marp: true
theme: default
class: invert
style: |
  section {
    background-color: #1e1e1e;
    color: #ffffff;
    font-family: 'Inter', sans-serif;
  }
  h1, h2, h3 {
    color: #ffffff;
  }
  strong {
    color: #ff4d4d; /* Red for highlights */
  }
  table {
    width: 100%;
  }
  th {
    background-color: #333333;
  }
---

# AI-Based Smart Surveillance System
## for Real-Time Violence and Gun Detection

**Presented by:** Rakshith
**Project/Department:** [Placeholder]
**Mentor:** [Placeholder]

---

# Problem Statement

* **Human Dependency:** Traditional CCTV heavily depends on continuous human monitoring.
* **Alert Fatigue:** Extended monitoring leads to delayed responses and operator fatigue.
* **False Alarms:** Standard weapon detectors often produce false alarms for unattended or isolated objects.
* **Solution:** An AI-assisted real-time surveillance system that provides contextual awareness to reduce false positives and improve response times.

---

# Project Objectives

1. **Edge-Native Spatial Detection** — **[COMPLETED]**
2. **Contextual Threat Validation using Pose Gating** — **[COMPLETED]**
3. Spatio-Temporal Violence Detection — [Planned]
4. Low-Light Enhancement using Zero-DCE — [Planned]

---

# Proposed System Architecture

A lightweight pipeline optimized for edge hardware (GTX 1650 4GB).

```mermaid
flowchart TD
    A[Camera / Webcam Feed] --> B[Video Frames]
    B --> C[YOLOv10 Weapon Detection]
    B --> D[YOLOv8 Human Pose Estimation]
    C --> E[Pose-Gated Threat Validation]
    D --> E
    E --> F{Threat / Normal Classification}
    F -->|Future Work| G[Alert + Dashboard]
```

---

# Objective 1: Weapon Detection

* **Dataset:** YouTube-GDD (5,000 images, YOLO-format annotations)
* **Classes:** Person and Gun
* **Model Selection:** YOLOv10-N (Nano)
* **Hardware:** Trained locally on NVIDIA GTX 1650 4GB
* **Configuration:** Image size 416×416 (Optimized for limited VRAM)
* **Status:** Initial 2-epoch preliminary training and validation completed to verify the pipeline.

---

# Weapon Detection Results
*(Preliminary 2-Epoch Validation)*

**Person:**
* Precision ≈ 0.817
* Recall ≈ 0.843
* mAP50 ≈ 0.632

**Gun:**
* Precision ≈ 0.345
* Recall ≈ 0.433
* mAP50 ≈ 0.241

**Performance:** Inference ≈ 3.7 ms/image. 
*Note: Further training epochs are required for a production-quality model.*

---

# Objective 2: Pose-Gated Threat Validation

Instead of just finding a gun, the system looks for **context**.

```mermaid
flowchart LR
    A[Person Detected] --> B[Wrist Keypoint Identified]
    C[Gun Detected] --> D[Gun Bounding Box Center]
    B --> E((Distance Calculation))
    D --> E
    E --> F[Normalized Distance Check]
    F --> G{Threat Decision}
```

* Distance between wrist and weapon is normalized against person size.
* **Decision:** Is the weapon actively held/brandished?

---

# Live Prototype Demonstration

Real-world webcam validation performed successfully:

* **Hardware:** NVIDIA GTX 1650 (CUDA successfully initialized)
* **Models:** YOLOv10 (Weapons) + YOLOv8-Pose (Keypoints) running concurrently
* **Performance:** Achieved **~15–25 FPS** during live testing
* **Validation:** 100-frame automated test completed without errors
* **Logic:** Successfully calculated normalized distance and displayed **SAFE** vs **THREAT** status based on spatial context

---

# What is Different?

| Feature | Existing Systems | Our Approach |
| :--- | :--- | :--- |
| **Detection Scope** | Detect weapon only | Weapon detection + human pose context |
| **Context Awareness** | Focuses on object presence | Uses wrist-to-weapon spatial relationship |
| **False Alarms** | High (e.g., unattended weapons trigger alerts) | Reduced (distinguishes active/held weapons) |
| **Hardware** | Often requires heavy cloud compute | Designed for real-time edge processing (local GPU) |

---

# Current Status & Next Steps

**COMPLETED:**
✅ Dataset preparation
✅ YOLOv10 weapon detection prototype
✅ Preliminary model training/validation
✅ Pose-gated contextual validation
✅ Real webcam testing

**NEXT STEPS:**
➡️ Improve YOLOv10 training for higher accuracy
➡️ Add violence detection using temporal modeling
➡️ Add Zero-DCE low-light enhancement
➡️ Build alert/dashboard system
➡️ Evaluate complete system

**Summary:** Current work successfully demonstrates the core weapon detection and contextual threat validation pipeline.
