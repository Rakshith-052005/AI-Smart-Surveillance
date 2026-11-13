import os
import sys
import cv2
import math
import argparse
from pathlib import Path
import numpy as np
from ultralytics import YOLO
import torch

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.alert_system import AlertSystem

def parse_args():
    parser = argparse.ArgumentParser(description="Contextual Threat Validation using Pose-Gated Weapon Detection.")
    parser.add_argument('--source', type=str, default='0', help='Video source: 0 for webcam, or path to video file.')
    
    # Priority: 100-epoch model -> 50-epoch fallback
    weights_100 = str(PROJECT_ROOT / "training" / "yolov10n_youtube_gdd_100" / "weights" / "best.pt")
    weights_50 = str(PROJECT_ROOT / "training" / "yolov10n_youtube_gdd_50" / "weights" / "best.pt")
    default_weights = weights_100 if os.path.exists(weights_100) else weights_50
    
    parser.add_argument('--weapon-weights', type=str, default=default_weights, help='Path to weapon detection weights.')
    parser.add_argument('--pose-weights', type=str, default='yolov8n-pose.pt', help='Path to pose estimation weights.')
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold for weapon detection.')
    parser.add_argument('--pose-conf', type=float, default=0.5, help='Confidence threshold for pose detection.')
    parser.add_argument('--threshold', type=float, default=0.35, help='Normalized distance threshold for weapon holding.')
    parser.add_argument('--confirm-frames', type=int, default=5, help='Number of consecutive frames for confirmed threat.')
    parser.add_argument('--test-frames', type=int, default=0, help='Number of frames to process before exiting automatically (0 = infinite).')
    parser.add_argument('--no-alerts', action='store_true', help='Disable automated alert snapshots, logging and sounds.')
    return parser.parse_args()

def calculate_hand_weapon_distance(wrist_kp, weapon_center):
    """
    Calculates Euclidean distance between wrist keypoint and weapon center.
    wrist_kp: (x, y) tuple of the wrist keypoint
    weapon_center: (x, y) tuple of the weapon's bounding box center
    """
    return math.sqrt((wrist_kp[0] - weapon_center[0])**2 + (wrist_kp[1] - weapon_center[1])**2)

def classify_threat(gun_boxes, persons_boxes, persons_keypoints, hand_weapon_threshold):
    """
    Classifies threat states.
    Returns a list of dicts with weapon details and threat status.
    Threat states:
    - WEAPON HELD: gun detected + person detected + wrist sufficiently close to gun
    - POSSIBLE THREAT: gun and person detected but wrist/keypoint confidence or distance is borderline
    - WEAPON UNATTENDED: gun detected but no nearby human wrist
    """
    
    results = []
    
    for gun in gun_boxes:
        gx1, gy1, gx2, gy2 = gun[:4]
        gx, gy = (gx1 + gx2) / 2, (gy1 + gy2) / 2
        gun_center = (gx, gy)
        
        min_dist = float('inf')
        best_norm_dist = float('inf')
        best_person = None
        best_wrist = None
        
        for p_idx, person in enumerate(persons_boxes):
            px1, py1, px2, py2 = person[:4]
            
            # Calculate bounding box diagonal of person
            p_diag = math.sqrt((px2 - px1)**2 + (py2 - py1)**2)
            if p_diag == 0:
                continue
                
            kps = persons_keypoints[p_idx]
            
            # YOLOv8 pose keypoints indices: 9 for left wrist, 10 for right wrist
            left_wrist = kps[9] if len(kps) > 9 else None
            right_wrist = kps[10] if len(kps) > 10 else None
            
            for wrist in [left_wrist, right_wrist]:
                if wrist is not None and len(wrist) >= 3 and wrist[2] > 0.3: # x, y, conf
                    dist = calculate_hand_weapon_distance((wrist[0], wrist[1]), gun_center)
                    norm_dist = dist / p_diag
                    
                    if norm_dist < best_norm_dist:
                        best_norm_dist = norm_dist
                        min_dist = dist
                        best_person = person
                        best_wrist = wrist
                        
        status = "WEAPON UNATTENDED"
        
        if best_person is not None:
            if best_norm_dist <= hand_weapon_threshold:
                status = "WEAPON HELD"
            elif best_norm_dist <= hand_weapon_threshold * 1.5:
                status = "POSSIBLE THREAT"
            else:
                status = "WEAPON UNATTENDED"
                
        results.append({
            'gun_box': gun,
            'gun_center': gun_center,
            'person_box': best_person,
            'wrist': best_wrist,
            'norm_dist': best_norm_dist if best_norm_dist != float('inf') else -1,
            'status': status
        })
        
    return results

def main():
    args = parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device} (Optimized for GTX 1650 4GB where available)")
    
    print("Loading weapon detection model...")
    weapon_model = YOLO(args.weapon_weights).to(device)
    
    print("Loading pose estimation model (yolov8n-pose)...")
    pose_model = YOLO(args.pose_weights).to(device)
    
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        print(f"Error: Could not open video source {args.source}")
        return
        
    consecutive_held_frames = 0
    alert_system = None if args.no_alerts else AlertSystem(base_dir=str(PROJECT_ROOT / "alerts"))
    
    cv2.namedWindow("Pose-Gated Weapon Detection", cv2.WINDOW_NORMAL)
    
    print(f"Starting inference on source {args.source}. Press 'q' to quit.")
    
    import time
    prev_time = time.time()
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("End of video stream or cannot fetch frame.")
            break
            
        frame_count += 1
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time
        
        # 1. Weapon Detection
        weapon_results = weapon_model.predict(frame, conf=args.conf, verbose=False, device=device)
        gun_boxes = []
        for r in weapon_results:
            boxes = r.boxes.data.cpu().numpy()
            for box in boxes:
                cls_id = int(box[5])
                class_name = weapon_model.names[cls_id].lower()
                # Gather guns/weapons
                if "gun" in class_name or "weapon" in class_name or "pistol" in class_name or "rifle" in class_name or len(weapon_model.names) == 1:
                    gun_boxes.append(box)

        # 2. Pose Detection
        pose_results = pose_model.predict(frame, conf=args.pose_conf, verbose=False, device=device)
        persons_boxes = []
        persons_keypoints = []
        
        for r in pose_results:
            if r.boxes is not None and r.keypoints is not None:
                boxes = r.boxes.data.cpu().numpy()
                keypoints = r.keypoints.data.cpu().numpy() 
                
                for i, box in enumerate(boxes):
                    cls_id = int(box[5])
                    if cls_id == 0: # person class in COCO
                        persons_boxes.append(box)
                        persons_keypoints.append(keypoints[i])
                        
        # 3. Classify Threat
        threats = classify_threat(gun_boxes, persons_boxes, persons_keypoints, args.threshold)
        
        # 4. Temporal Confirmation
        is_held_current_frame = any(t['status'] == "WEAPON HELD" for t in threats)
        
        if is_held_current_frame:
            consecutive_held_frames += 1
        else:
            consecutive_held_frames = 0
            
        confirmed_threat = consecutive_held_frames >= args.confirm_frames
        
        # 5. Drawing
        draw_frame = frame.copy()
        
        # Draw Persons and Skeleton
        for p_idx, person in enumerate(persons_boxes):
            px1, py1, px2, py2 = map(int, person[:4])
            cv2.rectangle(draw_frame, (px1, py1), (px2, py2), (255, 0, 0), 2)
            cv2.putText(draw_frame, "Person", (px1, py1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
            kps = persons_keypoints[p_idx]
            
            # Draw simplified skeleton - focusing on arms for this task
            # Keypoints: 5(L shoulder), 6(R shoulder), 7(L elbow), 8(R elbow), 9(L wrist), 10(R wrist)
            skeleton_links = [(5, 7), (7, 9), (6, 8), (8, 10)]
            
            for (p1, p2) in skeleton_links:
                if len(kps) > max(p1, p2) and kps[p1][2] > 0.3 and kps[p2][2] > 0.3:
                    x1, y1 = int(kps[p1][0]), int(kps[p1][1])
                    x2, y2 = int(kps[p2][0]), int(kps[p2][1])
                    cv2.line(draw_frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
            
            # Draw wrists explicitly
            for w_idx in [9, 10]:
                if len(kps) > w_idx and kps[w_idx][2] > 0.3:
                    wx, wy = int(kps[w_idx][0]), int(kps[w_idx][1])
                    cv2.circle(draw_frame, (wx, wy), 5, (0, 255, 255), -1)
                    
        # Draw Guns and Threat Status
        for t in threats:
            gun = t['gun_box']
            gx1, gy1, gx2, gy2 = map(int, gun[:4])
            
            if t['status'] == "WEAPON HELD":
                color = (0, 0, 255) # Red
            elif t['status'] == "POSSIBLE THREAT":
                color = (0, 165, 255) # Orange
            else:
                color = (0, 255, 0) # Green
                
            cv2.rectangle(draw_frame, (gx1, gy1), (gx2, gy2), color, 2)
            
            # Display status
            cv2.putText(draw_frame, f"{t['status']}", (gx1, gy1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            if t['norm_dist'] != -1:
                cv2.putText(draw_frame, f"Dist: {t['norm_dist']:.2f}", (gx1, gy1 - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
            # Draw line from wrist to gun
            if t['wrist'] is not None:
                wx, wy = int(t['wrist'][0]), int(t['wrist'][1])
                gcx, gcy = int(t['gun_center'][0]), int(t['gun_center'][1])
                cv2.line(draw_frame, (wx, wy), (gcx, gcy), color, 2)
                
        # Draw Confirmed Threat Alert
        if confirmed_threat:
            cv2.putText(draw_frame, "CONFIRMED THREAT", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            if alert_system is not None:
                norm_d = float(threats[0]['norm_dist']) if threats and threats[0]['norm_dist'] != -1 else 0.0
                alert_system.trigger_alert(
                    threat_type="WEAPON_HELD_CONFIRMED",
                    frame=draw_frame,
                    confidence=max(0.5, 1.0 - norm_d),
                    details={
                        "threat_status": "WEAPON HELD",
                        "norm_distance": round(norm_d, 3),
                        "consecutive_frames": consecutive_held_frames
                    }
                )
            
        # Draw FPS
        cv2.putText(draw_frame, f"FPS: {fps:.1f}", (20, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
        cv2.imshow("Pose-Gated Weapon Detection", draw_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Quitting inference.")
            break
            
        if args.test_frames > 0 and frame_count >= args.test_frames:
            print(f"Processed {args.test_frames} frames. Exiting auto-test.")
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
