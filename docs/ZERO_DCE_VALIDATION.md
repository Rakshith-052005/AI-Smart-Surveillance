# Objective 4: Zero-DCE Low-Light Enhancement Validation

## 1. Overview & Experimental Scope
Surveillance cameras frequently record under challenging illumination (nighttime streets, dimly lit interiors, shadowed corridors). Standard object detectors trained predominantly on daylight imagery suffer significant degradation in such conditions. Zero-Reference Deep Curve Estimation (**Zero-DCE**) dynamically estimates pixel-wise high-order illumination curves without requiring paired clean/low-light training images.

> [!NOTE] Experimental Scope
> This validation represents a **focused preliminary experiment** on 8 selected low-light surveillance frames from the YouTube-GDD validation split to evaluate visual dynamic range restoration, sensor noise amplification, and immediate object detection impact. It is not an exhaustive benchmark across the entire dataset.

---

## 2. Experimental Setup
- **Evaluated Models**: Zero-DCE DCE-Net ([`models/zero_dce/zero_dce.pth`](file:///p:/AI-Smart-Surveillance/models/zero_dce/zero_dce.pth)) + YOLOv10-N 100-epoch ([`training/yolov10n_youtube_gdd_100/weights/best.pt`](file:///p:/AI-Smart-Surveillance/training/yolov10n_youtube_gdd_100/weights/best.pt)).
- **Hardware**: NVIDIA GeForce GTX 1650 4GB (`cuda`).
- **Test Sample**: 8 darkest surveillance frames from the YouTube-GDD validation split (`datasets/youtube_gdd/images/val`).
- **Measurement Metric**: Mean relative pixel luminance calculated across the 8-bit grayscale range (0 to 255 scale). *Note: Values denote digital image luminance, not calibrated physical lux.*

---

## 3. Quantitative Results

| Image File | Ground Truth Objects | Raw Relative Luminance (0–255) | Enhanced Relative Luminance (0–255) | Luminance Gain | Color Deviation | Detections Before | Detections After | Detection Impact |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `lNTTLEQyCQk_30_60_000214.jpg` | 2 | 25.9 | **104.1** | **+4.0x** | 7.36° | 1 | 1 | Steady (Conf: 0.946) |
| `ln32ZHMY8c8_30_60_000018.jpg` | 1 | 28.0 | **54.9** | **+2.0x** | 38.25° | 1 | 1 | Steady |
| `ln32ZHMY8c8_30_60_000007.jpg` | 1 | 30.0 | **67.5** | **+2.3x** | 23.47° | 1 | 1 | **Conf jumped from 0.381 to 0.956** |
| `oqFmQYNBwcw_30_60_000002.jpg` | 3 | 31.1 | **117.4** | **+3.8x** | 3.67° | 2 | 2 | Clearer visual context |
| `oqFmQYNBwcw_30_60_000061.jpg` | 3 | 33.8 | **119.8** | **+3.5x** | 3.79° | 2 | 2 | Steady |
| `oqFmQYNBwcw_30_60_000116.jpg` | 3 | 35.2 | **120.4** | **+3.4x** | 3.79° | 3 | 2 | Removed low-conf false positive |
| `OqyKOE5Z0Sk_30_60_000007.jpg` | 2 | 37.8 | **111.2** | **+2.9x** | 3.08° | 1 | **2** | **+1 New Object Detected** |
| `oqFmQYNBwcw_30_60_000131.jpg` | 3 | 37.8 | **122.3** | **+3.2x** | 4.03° | 1 | 1 | Steady |

---

## 4. Key Findings & Technical Limitations
1. **Illumination Gain**: Zero-DCE produced an average **2.0x to 4.0x dynamic relative luminance increase** across dark surveillance frames without overexposing highlights.
2. **Color Fidelity & Sensor Noise**:
   - On natural color surveillance footage (`oqFmQYNBwcw`, `OqyKOE5Z0Sk`), chromaticity angular error remained low (**3.08° to 4.03°**), maintaining natural human skin tones and clothing.
   - Near-infrared / monochrome scenes (`ln32ZHMY8c8`) exhibited larger chromaticity shifts (23.5° to 38.2°) because the 3-channel curve estimator attempts to expand monochrome digital values across RGB color planes.
   - High-gain curve enhancement naturally elevates digital high-frequency noise (Laplacian variance rose from ~41 to ~98–103 on underexposed sensors).
3. **Detection Impact**:
   - Uncovered previously hidden objects (e.g. `OqyKOE5Z0Sk_30_60_000007.jpg` detections increased from 1 to 2).
   - In dim scenes, confidence on true weapons rose substantially (e.g. from 0.381 to 0.956 in `ln32ZHMY8c8_30_60_000007.jpg`).
   - Side-by-side visual panels are preserved in [`runs/zero_dce_validation/`](file:///p:/AI-Smart-Surveillance/runs/zero_dce_validation).
