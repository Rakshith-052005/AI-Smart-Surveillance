"""
AI Smart Surveillance - Unified Real-Time Surveillance Pipeline
Integrates:
1. Zero-DCE (Low-Light Adaptive Image Enhancement)
2. YOLOv10 (Edge-Native Spatial Weapon Detection)
3. YOLOv8-Pose (Contextual Pose-Gated Threat Validation)
4. FuseMamba-VD (Spatio-Temporal Violence Detection)
5. AlertSystem (Automated Incident Logging, Archiving & Alarms)
"""

import os
import sys
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.zero_dce import ZeroDCEEnhancer
from modules.violence_detector import FuseMambaViolenceDetector
from modules.alert_system import AlertSystem


def parse_args():
    parser = argparse.ArgumentParser(description="AI Smart Surveillance - Unified Multi-Modal Pipeline")
    parser.add_argument('--source', type=str, default='0', help='Video source: 0 for webcam or path to video file.')

    # Weights
    w100 = str(PROJECT_ROOT / "training" / "yolov10n_youtube_gdd_100" / "weights" / "best.pt")
    w50 = str(PROJECT_ROOT / "training" / "yolov10n_youtube_gdd_50" / "weights" / "best.pt")
    default_weapon = w100 if os.path.exists(w100) else w50

    v_best = str(PROJECT_ROOT / "models" / "violence" / "spatiotemporal_ssm_best.pt")
    v_alt = str(PROJECT_ROOT / "models" / "violence" / "fusemamba_vd.pt")
    default_violence = v_best if os.path.exists(v_best) else v_alt

    parser.add_argument('--weapon-weights', type=str, default=default_weapon, help='YOLOv10 weapon detection weights.')
    parser.add_argument('--pose-weights', type=str, default='yolov8n-pose.pt', help='YOLOv8-Pose model weights.')
    parser.add_argument('--zero-dce-weights', type=str, default=str(PROJECT_ROOT / "models" / "zero_dce" / "zero_dce.pth"))
    parser.add_argument('--violence-weights', type=str, default=default_violence, help='Edge Spatio-Temporal SSM (Mamba-inspired) weights.')

    # Thresholds
    parser.add_argument('--conf', type=float, default=0.5, help='Weapon confidence threshold.')
    parser.add_argument('--pose-conf', type=float, default=0.5, help='Pose keypoint confidence threshold.')
    parser.add_argument('--threshold', type=float, default=0.35, help='Normalized distance threshold for weapon holding.')
    parser.add_argument('--confirm-frames', type=int, default=5, help='Consecutive frames for confirmed weapon threat.')
    parser.add_argument('--violence-threshold', type=float, default=0.60, help='Violence probability threshold.')
    parser.add_argument('--low-light-thresh', type=float, default=75.0, help='Luminance threshold to trigger Zero-DCE.')

    # Toggles
    parser.add_argument('--disable-dce', action='store_true', help='Disable Zero-DCE low-light enhancement.')
    parser.add_argument('--disable-violence', action='store_true', help='Disable violence detection.')
    parser.add_argument('--disable-alerts', action='store_true', help='Disable automated alerting system.')
    parser.add_argument('--headless', action='store_true', help='Run headless without cv2.imshow GUI.')
    parser.add_argument('--test-frames', type=int, default=0, help='Exit after processing N frames (0 = infinite).')

    return parser.parse_args()


def calculate_euclidean(pt1, pt2):
    return np.sqrt((pt1[0] - pt2[0])**2 + (pt1[1] - pt2[1])**2)


def classify_weapon_threats(gun_boxes, persons_boxes, persons_keypoints, hand_weapon_threshold):
    """
    Evaluates contextual threat by measuring normalized wrist-to-gun Euclidean distance.
    NOTE: Wrist-to-gun proximity provides contextual geometric correlation,
    not definitive proof of physical biological grasp or legal possession.
    """
    """
    results = []
    for gun in gun_boxes:
        gx1, gy1, gx2, gy2 = gun[:4]
        gun_center = ((gx1 + gx2) / 2.0, (gy1 + gy2) / 2.0)

        min_norm_dist = float('inf')
        best_wrist = None
        best_person = None

        for p_idx, person in enumerate(persons_boxes):
            px1, py1, px2, py2 = person[:4]
            p_diag = np.sqrt((px2 - px1)**2 + (py2 - py1)**2)
            if p_diag < 1e-3:
                continue

            kps = persons_keypoints[p_idx]
            # Keypoints 9 (left wrist) and 10 (right wrist) in COCO format
            wrists = []
            if len(kps) > 10:
                if kps[9][2] > 0.3:
                    wrists.append((kps[9][0], kps[9][1]))
                if kps[10][2] > 0.3:
                    wrists.append((kps[10][0], kps[10][1]))

            for w in wrists:
                raw_d = calculate_euclidean(w, gun_center)
                norm_d = raw_d / p_diag
                if norm_d < min_norm_dist:
                    min_norm_dist = norm_d
                    best_wrist = w
                    best_person = person

        # Classify threat state
        if min_norm_dist <= hand_weapon_threshold:
            status = "WEAPON HELD"
        elif min_norm_dist <= hand_weapon_threshold * 1.5:
            status = "POSSIBLE THREAT"
        else:
            status = "WEAPON UNATTENDED"

        results.append({
            'gun_box': gun,
            'gun_center': gun_center,
            'status': status,
            'norm_dist': min_norm_dist if min_norm_dist != float('inf') else -1.0,
            'wrist': best_wrist,
            'person': best_person
        })

    return results


def run_pipeline():
    args = parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("=" * 70)
    print("AI SMART SURVEILLANCE - UNIFIED MULTI-MODAL SYSTEM")
    print(f"Device: {device} | CUDA Available: {torch.cuda.is_available()}")
    print("=" * 70)

    # 1. Initialize Zero-DCE
    enhancer = None
    if not args.disable_dce:
        print("[Pipeline] Initializing Zero-DCE Low-Light Enhancer...")
        enhancer = ZeroDCEEnhancer(
            weights_path=args.zero_dce_weights,
            device=device,
            low_light_threshold=args.low_light_thresh
        )

    # 2. Initialize YOLO Models
    print(f"[Pipeline] Loading Weapon Model: {args.weapon_weights}")
    weapon_model = YOLO(args.weapon_weights).to(device)

    print(f"[Pipeline] Loading Pose Model: {args.pose_weights}")
    pose_model = YOLO(args.pose_weights).to(device)

    # 3. Initialize FuseMamba-VD
    violence_detector = None
    if not args.disable_violence:
        print(f"[Pipeline] Initializing FuseMamba-VD Violence Detector: {args.violence_weights}")
        violence_detector = FuseMambaViolenceDetector(
            weights_path=args.violence_weights,
            violence_threshold=args.violence_threshold,
            device=device
        )

    # 4. Initialize Alert System
    alert_system = None
    if not args.disable_alerts:
        alert_system = AlertSystem(base_dir=str(PROJECT_ROOT / "alerts"), cooldown_seconds=4.0)

    # Open Video Source
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[Pipeline Error] Failed to open video source: {args.source}")
        return

    consecutive_threat_frames = 0
    frame_count = 0
    prev_time = time.time()

    if not args.headless:
        cv2.namedWindow("AI Smart Surveillance - Unified Stream", cv2.WINDOW_NORMAL)

    print(f"[Pipeline] Stream started. Source: {args.source}. Ready.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("[Pipeline] Stream ended or frame not available.")
            break

        frame_count += 1
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0.0
        prev_time = curr_time

        # Step 1: Low-Light Adaptive Enhancement (Zero-DCE)
        was_enhanced = False
        proc_frame = frame
        if enhancer is not None:
            proc_frame, was_enhanced = enhancer.enhance(frame)

        # Step 2: Weapon & Person Detection (YOLOv10)
        w_res = weapon_model.predict(proc_frame, conf=args.conf, verbose=False, device=device)
        gun_boxes = []
        for r in w_res:
            for box in r.boxes.data.cpu().numpy():
                cls_id = int(box[5])
                cls_name = weapon_model.names[cls_id].lower()
                if "gun" in cls_name or "weapon" in cls_name or len(weapon_model.names) == 1:
                    gun_boxes.append(box)

        # Step 3: Human Pose Estimation (YOLOv8-Pose)
        p_res = pose_model.predict(proc_frame, conf=args.pose_conf, verbose=False, device=device)
        persons_boxes = []
        persons_kps = []
        for r in p_res:
            if r.keypoints is not None:
                boxes = r.boxes.data.cpu().numpy()
                kps = r.keypoints.data.cpu().numpy()
                for b, k in zip(boxes, kps):
                    persons_boxes.append(b)
                    persons_kps.append(k)

        # Step 4: Pose-Gated Contextual Threat Validation
        threats = classify_weapon_threats(gun_boxes, persons_boxes, persons_kps, args.threshold)
        is_held = any(t['status'] == "WEAPON HELD" for t in threats)
        if is_held:
            consecutive_threat_frames += 1
        else:
            consecutive_threat_frames = 0
        confirmed_weapon_threat = consecutive_threat_frames >= args.confirm_frames

        # Step 5: Spatio-Temporal Violence Detection (FuseMamba-VD)
        is_violent, violence_score, violence_status = False, 0.0, "NORMAL"
        if violence_detector is not None:
            primary_kps = persons_kps[0] if len(persons_kps) > 0 else None
            is_violent, violence_score, violence_status = violence_detector.update_and_predict(proc_frame, primary_kps)

        # Step 6: Automated Incident Alerting
        if alert_system is not None:
            if confirmed_weapon_threat:
                norm_d = float(threats[0]['norm_dist']) if threats and threats[0]['norm_dist'] != -1 else 0.0
                alert_system.trigger_alert(
                    threat_type="CONFIRMED_WEAPON_HELD",
                    frame=proc_frame,
                    confidence=max(0.5, 1.0 - norm_d),
                    details={
                        "norm_distance": round(norm_d, 3),
                        "consecutive_frames": consecutive_threat_frames,
                        "low_light_enhanced": was_enhanced
                    }
                )
            if is_violent:
                alert_system.trigger_alert(
                    threat_type="VIOLENCE_DETECTED",
                    frame=proc_frame,
                    confidence=violence_score,
                    details={
                        "violence_score": round(violence_score, 3),
                        "low_light_enhanced": was_enhanced
                    }
                )

        # Step 7: Visualization Overlay
        draw_frame = proc_frame.copy()

        # Draw persons
        for person in persons_boxes:
            px1, py1, px2, py2 = map(int, person[:4])
            cv2.rectangle(draw_frame, (px1, py1), (px2, py2), (255, 165, 0), 2)
            cv2.putText(draw_frame, "Person", (px1, py1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 2)

        # Draw weapon threats
        for t in threats:
            gx1, gy1, gx2, gy2 = map(int, t['gun_box'][:4])
            if t['status'] == "WEAPON HELD":
                color = (0, 0, 255)  # Red
            elif t['status'] == "POSSIBLE THREAT":
                color = (0, 255, 255)  # Yellow
            else:
                color = (0, 255, 0)  # Green

            cv2.rectangle(draw_frame, (gx1, gy1), (gx2, gy2), color, 2)
            cv2.putText(draw_frame, t['status'], (gx1, gy1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            if t['norm_dist'] != -1:
                cv2.putText(draw_frame, f"Dist: {t['norm_dist']:.2f}", (gx1, gy1 - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            if t['wrist'] is not None:
                wx, wy = int(t['wrist'][0]), int(t['wrist'][1])
                gcx, gcy = int(t['gun_center'][0]), int(t['gun_center'][1])
                cv2.line(draw_frame, (wx, wy), (gcx, gcy), color, 2)

        # Draw Status Banners
        y_banner = 40
        if confirmed_weapon_threat:
            cv2.putText(draw_frame, "ALERT: CONFIRMED WEAPON THREAT!", (20, y_banner), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
            y_banner += 35

        if is_violent:
            cv2.putText(draw_frame, f"ALERT: VIOLENCE DETECTED ({violence_score:.2f})", (20, y_banner), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
            y_banner += 35

        # Status telemetry HUD
        hud_text = f"FPS: {fps:.1f} | Zero-DCE: {'ON (Enhanced)' if was_enhanced else 'STANDBY'} | Mamba-VD: {violence_status}"
        cv2.putText(draw_frame, hud_text, (20, draw_frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        if not args.headless:
            cv2.imshow("AI Smart Surveillance - Unified Stream", draw_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[Pipeline] User requested quit.")
                break

        if args.test_frames > 0 and frame_count >= args.test_frames:
            print(f"[Pipeline] Processed {args.test_frames} frames. Auto-test exit.")
            break

    cap.release()
    if not args.headless:
        cv2.destroyAllWindows()
    print("[Pipeline] Closed gracefully.")


if __name__ == '__main__':
    run_pipeline()

