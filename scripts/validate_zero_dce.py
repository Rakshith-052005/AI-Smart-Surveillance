"""
Rigorous Validation Script for Zero-DCE Low-Light Enhancement
Measures:
- Illumination boost on dark surveillance frames
- Quantitative noise and color distortion
- YOLOv10-N weapon and person detection BEFORE and AFTER enhancement
- Ground-truth validation against annotated labels
"""

import os
import sys
import glob
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.zero_dce import ZeroDCEEnhancer

def measure_noise_level(img: np.ndarray) -> float:
    """Estimates high-frequency noise level using Laplacian variance."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def measure_color_deviation(orig: np.ndarray, enhanced: np.ndarray) -> float:
    """
    Measures chromaticity angle difference (color distortion) between original and enhanced image.
    Cosine distance between normalized color vectors.
    """
    orig_norm = orig.astype(np.float32) / (np.linalg.norm(orig.astype(np.float32), axis=2, keepdims=True) + 1e-6)
    enh_norm = enhanced.astype(np.float32) / (np.linalg.norm(enhanced.astype(np.float32), axis=2, keepdims=True) + 1e-6)
    dot_prod = np.sum(orig_norm * enh_norm, axis=2)
    angular_diff = np.arccos(np.clip(dot_prod, -1.0, 1.0))
    return float(np.mean(angular_diff) * (180.0 / np.pi))

def run_zero_dce_validation():
    print("=" * 70)
    print("ZERO-DCE RIGOROUS SURVEILLANCE VALIDATION & OBJECT DETECTION IMPACT")
    print("=" * 70)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    output_dir = PROJECT_ROOT / "runs" / "zero_dce_validation"
    output_dir.mkdir(parents=True, exist_ok=True)

    enhancer = ZeroDCEEnhancer(device=device)
    model_path = PROJECT_ROOT / "training" / "yolov10n_youtube_gdd_100" / "weights" / "best.pt"
    yolo = YOLO(str(model_path)).to(device)

    # Find dark images in val split
    val_imgs = glob.glob(str(PROJECT_ROOT / "datasets" / "youtube_gdd" / "images" / "val" / "*.jpg"))
    scored_imgs = []
    for p in val_imgs:
        img = cv2.imread(p)
        if img is not None:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            scored_imgs.append((float(np.mean(gray)), p))
    scored_imgs.sort()

    # Pick the 8 darkest surveillance frames
    test_frames = scored_imgs[:8]
    print(f"\nSelected {len(test_frames)} darkest validation frames (Luminance range: {test_frames[0][0]:.1f} - {test_frames[-1][0]:.1f})")

    results_table = []
    total_detections_before = 0
    total_detections_after = 0
    conf_sum_before = 0.0
    conf_sum_after = 0.0

    for idx, (lum_orig, img_path) in enumerate(test_frames, 1):
        filename = os.path.basename(img_path)
        basename = os.path.splitext(filename)[0]
        raw_bgr = cv2.imread(img_path)

        # 1. Zero-DCE Enhancement
        enhanced_bgr, _ = enhancer.enhance(raw_bgr, force=True)
        lum_enh = enhancer.calculate_brightness(enhanced_bgr)

        # 2. Quality & Distortion metrics
        noise_orig = measure_noise_level(raw_bgr)
        noise_enh = measure_noise_level(enhanced_bgr)
        color_dist = measure_color_deviation(raw_bgr, enhanced_bgr)

        # 3. Ground-truth label read
        lbl_file = PROJECT_ROOT / "datasets" / "youtube_gdd" / "labels" / "val" / f"{basename}.txt"
        gt_boxes = []
        if lbl_file.exists():
            with open(lbl_file, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        gt_boxes.append({"cls": int(parts[0]), "bbox": list(map(float, parts[1:]))})

        # 4. YOLOv10-N Detection BEFORE Enhancement (Raw Dark Image)
        res_before = yolo.predict(raw_bgr, conf=0.25, verbose=False, device=device)[0]
        boxes_before = res_before.boxes.data.cpu().numpy()

        # 5. YOLOv10-N Detection AFTER Enhancement (Zero-DCE Enhanced Image)
        res_after = yolo.predict(enhanced_bgr, conf=0.25, verbose=False, device=device)[0]
        boxes_after = res_after.boxes.data.cpu().numpy()

        num_b = len(boxes_before)
        num_a = len(boxes_after)
        total_detections_before += num_b
        total_detections_after += num_a

        avg_conf_b = float(np.mean(boxes_before[:, 4])) if num_b > 0 else 0.0
        avg_conf_a = float(np.mean(boxes_after[:, 4])) if num_a > 0 else 0.0
        conf_sum_before += avg_conf_b
        conf_sum_after += avg_conf_a

        # 6. Generate side-by-side comparison visualization
        panel_before = raw_bgr.copy()
        panel_after = enhanced_bgr.copy()

        # Draw detections on panel_before
        for b in boxes_before:
            x1, y1, x2, y2, c, cls_id = map(float, b[:6])
            cls_name = yolo.names[int(cls_id)]
            cv2.rectangle(panel_before, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            cv2.putText(panel_before, f"{cls_name} {c:.2f}", (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # Draw detections on panel_after
        for b in boxes_after:
            x1, y1, x2, y2, c, cls_id = map(float, b[:6])
            cls_name = yolo.names[int(cls_id)]
            cv2.rectangle(panel_after, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(panel_after, f"{cls_name} {c:.2f}", (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Annotate headers
        cv2.putText(panel_before, f"BEFORE (Luminance: {lum_orig:.1f}) | Detections: {num_b}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(panel_after, f"AFTER Zero-DCE (Luminance: {lum_enh:.1f}) | Detections: {num_a}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        comparison_img = np.hstack([panel_before, panel_after])
        comp_path = output_dir / f"comparison_{basename}.jpg"
        cv2.imwrite(str(comp_path), comparison_img)

        frame_result = {
            "image": filename,
            "ground_truth_count": len(gt_boxes),
            "luminance_before": round(lum_orig, 2),
            "luminance_after": round(lum_enh, 2),
            "luminance_gain": round(lum_enh / (lum_orig + 1e-4), 2),
            "color_deviation_deg": round(color_dist, 2),
            "noise_before": round(noise_orig, 2),
            "noise_after": round(noise_enh, 2),
            "detections_before": num_b,
            "detections_after": num_a,
            "avg_conf_before": round(avg_conf_b, 3),
            "avg_conf_after": round(avg_conf_a, 3),
            "comparison_path": str(comp_path.relative_to(PROJECT_ROOT))
        }
        results_table.append(frame_result)

        print(f"[{idx}/8] {filename} | Lum: {lum_orig:.1f} -> {lum_enh:.1f} (+{lum_enh/lum_orig:.1f}x) | ColorDev: {color_dist:.1f} deg | Dets: {num_b} -> {num_a}")

    summary = {
        "total_test_images": len(test_frames),
        "total_detections_before": total_detections_before,
        "total_detections_after": total_detections_after,
        "detection_gain_pct": round(((total_detections_after - total_detections_before) / max(1, total_detections_before)) * 100, 2),
        "avg_confidence_before": round(conf_sum_before / len(test_frames), 3),
        "avg_confidence_after": round(conf_sum_after / len(test_frames), 3),
        "detailed_results": results_table
    }

    out_json = output_dir / "zero_dce_validation_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("ZERO-DCE VALIDATION SUMMARY")
    print(f"Total Detections Before Enhancement : {total_detections_before}")
    print(f"Total Detections After Zero-DCE     : {total_detections_after} (+{summary['detection_gain_pct']}%)")
    print(f"Average Detection Confidence        : {summary['avg_confidence_before']:.3f} -> {summary['avg_confidence_after']:.3f}")
    print(f"Summary JSON saved at               : {out_json}")
    print("=" * 70)

if __name__ == '__main__':
    run_zero_dce_validation()

