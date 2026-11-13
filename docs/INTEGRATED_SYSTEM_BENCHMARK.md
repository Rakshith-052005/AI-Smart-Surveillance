# End-to-End Integrated System Benchmark

## 1. Hardware & Test Configuration
- **Hardware**: NVIDIA GeForce GTX 1650 4GB (Laptop GPU, CUDA 12.8).
- **Test Stream**: 194 continuous frames of genuine CCTV surveillance video (`datasets/surveillance_166frames_test.mp4`).
- **Concurrent Models Loaded on GPU**:
  1. Zero-DCE Low-Light Enhancer ([`models/zero_dce/zero_dce.pth`](file:///p:/AI-Smart-Surveillance/models/zero_dce/zero_dce.pth))
  2. YOLOv10-N Weapon Detector (100-epoch trained, [`training/yolov10n_youtube_gdd_100/weights/best.pt`](file:///p:/AI-Smart-Surveillance/training/yolov10n_youtube_gdd_100/weights/best.pt))
  3. YOLOv8-N Pose Estimator ([`yolov8n-pose.pt`](file:///p:/AI-Smart-Surveillance/yolov8n-pose.pt))
  4. Edge Spatio-Temporal SSM Violence Detector ([`models/violence/spatiotemporal_ssm_best.pt`](file:///p:/AI-Smart-Surveillance/models/violence/spatiotemporal_ssm_best.pt))
  5. Automated Alert System (Rate-limited snapshot archiver and logger)

---

## 2. Quantitative Performance Metrics

| Metric | Measured Value | Analysis & Methodology |
| :--- | :--- | :--- |
| **Total Frames Processed** | **194 continuous frames** | Continuous CCTV stream processed without crashes |
| **End-to-End Throughput** | **19.85 FPS** | Real-time edge processing speed on GTX 1650 |
| **Average Frame Latency** | **50.38 ms** | Total multi-modal processing time per frame |
| **PyTorch Tensor Allocated VRAM** | **65.2 MB** | Active memory consumed by neural network tensors (`torch.cuda.memory_allocated()`) |
| **PyTorch Caching Reserved VRAM** | **102.0 MB** | Memory reserved by PyTorch caching allocator from GPU driver (`torch.cuda.memory_reserved()`) |
| **Total Card Memory Allocated** | **~2.5% of 4096 MB** | Exceptional efficiency, leaving >97% GPU memory free |
| **VRAM Leak Delta** | **-9.5 MB** | **Zero VRAM leak** over continuous 194 frames |
| **Process RAM Delta** | **+40.9 MB** | **Stable system working set** |

### Latency Breakdown per Stage
```text
Stage 1: Zero-DCE Luminance Check & Enhancement :  0.7 ms (Auto-pass-through on normal illumination)
Stage 2: YOLOv10-N Spatial Weapon Detection     : 16.1 ms
Stage 3: YOLOv8-N Human Pose Estimation         : 24.2 ms
Stage 4: Edge Spatio-Temporal SSM Violence Model:  9.3 ms
Stage 5: Pose-Gating Logic & Alert Dispatcher   : <0.1 ms
------------------------------------------------------------------
Total End-to-End Latency                        : ~50.4 ms (~19.8 FPS)
```

---

## 3. Threat Assessment & Alert Verification
> [!IMPORTANT]
> **Contextual Geometric Correlation vs. Physical Possession**:
> The 2D Euclidean distance between wrist keypoints and weapon bounding boxes provides **contextual geometric correlation** to filter out isolated or unattended weapons. It does **not** constitute legal proof or biological contact of weapon possession, as 2D perspective overlap and occlusions can cause geometric proximity.

- **Violence Alert (CCTV Video `fi056.mp4`)**:
  - Model confidence: **0.624** (sequence score: 0.854 on active fight).
  - Result: Dispatched alert `INC-20261109_115412_171`, archived snapshot `alerts/snapshots/genuine_violence_detected_20261109_115412_171.jpg`.
  - Rate Limiter: 63 duplicate alert triggers successfully blocked during the ongoing altercation.
- **Weapon Threat Alert (Surveillance Frame `oqFmQYNBwcw_30_60_000002.jpg`)**:
  - Normalized Wrist-to-Gun Distance: **0.144** (within the $\le 0.35$ contextual threshold).
  - 5-frame temporal confirmation condition satisfied.
  - Result: Dispatched alert `INC-20261109_115415_562` (Confidence: 0.856), archived snapshot.
  - Rate Limiter: 5 duplicate alert triggers successfully blocked.
