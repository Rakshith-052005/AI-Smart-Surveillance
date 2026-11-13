# Objective 3: Spatio-Temporal Violence Detection Evaluation

## 1. Architectural Distinction & Research Context
- **Published Research Architecture (FuseMamba-VD)**:
  - Reference: *FuseMamba-VD: Dual Branch VideoMamba with Gated Class Token Fusion for Violence Detection* (Damith et al., 2024 / IEEE AVSS).
  - The published research model is built on an end-to-end VideoMamba vision backbone that requires custom C++/CUDA kernel compilation (`mamba-ssm` / `causal-conv1d` with `bimamba=True`), which is tied to Linux environments and incompatible with Windows PyTorch without custom build tools.
- **Implemented Edge Architecture (Edge Spatio-Temporal SSM)**:
  - Implemented in [`modules/violence_detector.py`](file:///p:/AI-Smart-Surveillance/modules/violence_detector.py).
  - Utilizes a pure PyTorch Selective State Space Model (S6) core with dynamic input-dependent discretization ($\Delta, B, C$) running natively on Windows with CUDA acceleration on consumer GPUs (NVIDIA GTX 1650 4GB).
  - Multi-modal fusion combines:
    1. 64-dim spatial appearance and color distribution
    2. 32-dim inter-frame kinetic optical motion energy
    3. 32-dim human skeleton keypoint velocity vectors from YOLOv8-Pose

---

## 2. Dataset & Split Protocol
- **Dataset**: Surveillance Camera Fight Dataset (IPTA / Şeymanur Aktı et al.)
- **Total Real Surveillance Videos**: 300 clips (150 Fight, 150 NoFight)
- **Data Splitting (Seed = 42)**:
  - **Training Set (70%)**: 210 videos (105 Fight, 105 NoFight)
  - **Validation Set (15%)**: 44 videos (22 Fight, 22 NoFight)
  - **Test Set (15%, Strictly Unseen)**: 46 videos (23 Fight, 23 NoFight)

---

## 3. Training & Validation Performance
- **Optimizer**: AdamW (`lr=1e-3`, `weight_decay=1e-4`) with Cosine Annealing scheduler (30 epochs).
- **Best Validation Accuracy**: **70.45%** (Achieved at Epoch 7).
- **Saved Model Checkpoint**: [`models/violence/spatiotemporal_ssm_best.pt`](file:///p:/AI-Smart-Surveillance/models/violence/spatiotemporal_ssm_best.pt).

---

## 4. Evaluation on Strictly Unseen Test Set (46 Videos)

| Metric | Measured Value | Details |
| :--- | :--- | :--- |
| **Test Accuracy** | **69.57%** | 32 out of 46 unseen videos classified correctly |
| **Recall (Sensitivity)** | **82.61%** | 19 out of 23 real CCTV fights correctly detected (only 4 missed) |
| **Precision** | **65.52%** | 19 True Positives, 10 False Positives |
| **F1-Score** | **0.7308 (73.08%)** | Harmonic mean of precision and recall |

### Confusion Matrix (Test Set)
```text
                     Predicted NoFight    Predicted Fight
True NoFight (23)           13                  10
True Fight   (23)            4                  19
```

- **Confusion Matrix Plot**: Saved at [`training/violence_confusion_matrix.png`](file:///p:/AI-Smart-Surveillance/training/violence_confusion_matrix.png).
- **Per-Video Results**: Saved at [`training/violence_test_results.json`](file:///p:/AI-Smart-Surveillance/training/violence_test_results.json).

