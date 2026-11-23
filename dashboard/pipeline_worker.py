"""
Surveillance Pipeline Worker for AI Smart Surveillance.
Runs real-time multi-modal AI inference in a managed background thread.
"""

import os
import sys
import time
import queue
import threading
import base64
import traceback
from collections import deque
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List
import cv2
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.zero_dce import ZeroDCEEnhancer
from modules.violence_detector import EdgeSpatioTemporalSSMDetector
from modules.alert_system import AlertSystem
from dashboard.db import get_incident_counts


class SurveillancePipeline:
    """
    Core AI Surveillance Engine.
    Loads and runs:
    1. Zero-DCE (Low-Light Image Enhancement)
    2. YOLOv10-N (Weapon & Person Detection)
    3. YOLOv8-Pose (Human Pose Estimation & Wrist Tracking)
    4. Edge Spatio-Temporal SSM (Real-time Violence Detection)
    5. AlertSystem (Automated Threat Logging & Snapshot Archiving)
    """
    def __init__(
        self,
        device: Optional[str] = None,
        weapon_weights: Optional[str] = None,
        pose_weights: str = "yolov8n-pose.pt",
        zero_dce_weights: Optional[str] = None,
        violence_weights: Optional[str] = None,
        conf_thresh: float = 0.50,
        pose_conf: float = 0.50,
        wrist_dist_thresh: float = 0.35,
        violence_thresh: float = 0.60,
        low_light_thresh: float = 75.0,
        confirm_frames: int = 5,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.conf_thresh = conf_thresh
        self.pose_conf = pose_conf
        self.wrist_dist_thresh = wrist_dist_thresh
        self.violence_thresh = violence_thresh
        self.low_light_thresh = low_light_thresh
        self.confirm_frames = confirm_frames

        # Model Paths
        w100 = str(PROJECT_ROOT / "training" / "yolov10n_youtube_gdd_100" / "weights" / "best.pt")
        w50 = str(PROJECT_ROOT / "training" / "yolov10n_youtube_gdd_50" / "weights" / "best.pt")
        self.weapon_weights_path = weapon_weights or (w100 if os.path.exists(w100) else w50)

        self.pose_weights_path = pose_weights
        self.zero_dce_weights_path = zero_dce_weights or str(PROJECT_ROOT / "models" / "zero_dce" / "zero_dce.pth")

        v_best = str(PROJECT_ROOT / "models" / "violence" / "spatiotemporal_ssm_best.pt")
        v_alt = str(PROJECT_ROOT / "models" / "violence" / "fusemamba_vd.pt")
        self.violence_weights_path = violence_weights or (v_best if os.path.exists(v_best) else v_alt)

        self.model_status: Dict[str, Dict[str, Any]] = {}
        self._load_models()

        # Alert System
        self.alert_system = AlertSystem(
            base_dir=str(PROJECT_ROOT / "alerts"),
            cooldown_seconds=4.0,
            enable_audio=True
        )

        # Thread safety lock for dynamic runtime configuration
        self._config_lock = threading.Lock()

        # Performance, Multi-Rate & State Trackers
        self.frame_idx = 0
        self.cached_persons_boxes: List[np.ndarray] = []
        self.cached_persons_kps: List[np.ndarray] = []
        self.cached_violence: Tuple[bool, float, str] = (False, 0.0, "NORMAL")
        self.latency_window: deque = deque(maxlen=20)
        self.consecutive_threat_frames = 0
        self.violence_history: List[float] = []

    def update_thresholds(
        self,
        conf_thresh: Optional[float] = None,
        pose_conf: Optional[float] = None,
        wrist_dist_thresh: Optional[float] = None,
        violence_thresh: Optional[float] = None,
        low_light_thresh: Optional[float] = None,
        confirm_frames: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Thread-safely update detection and alert thresholds at runtime without reloading models.
        Validates input ranges and preserves existing values if an input is invalid or None.
        """
        with self._config_lock:
            if conf_thresh is not None:
                try:
                    val = float(conf_thresh)
                    if 0.01 <= val <= 1.0:
                        self.conf_thresh = val
                except (ValueError, TypeError):
                    pass

            if pose_conf is not None:
                try:
                    val = float(pose_conf)
                    if 0.01 <= val <= 1.0:
                        self.pose_conf = val
                except (ValueError, TypeError):
                    pass

            if wrist_dist_thresh is not None:
                try:
                    val = float(wrist_dist_thresh)
                    if 0.01 <= val <= 2.0:
                        self.wrist_dist_thresh = val
                except (ValueError, TypeError):
                    pass

            if violence_thresh is not None:
                try:
                    val = float(violence_thresh)
                    if 0.01 <= val <= 1.0:
                        self.violence_thresh = val
                        if self.violence_detector is not None:
                            self.violence_detector.violence_threshold = val
                except (ValueError, TypeError):
                    pass

            if low_light_thresh is not None:
                try:
                    val = float(low_light_thresh)
                    if 0.0 <= val <= 255.0:
                        self.low_light_thresh = val
                        if self.enhancer is not None:
                            self.enhancer.low_light_threshold = val
                except (ValueError, TypeError):
                    pass

            if confirm_frames is not None:
                try:
                    val = int(confirm_frames)
                    if val >= 1:
                        self.confirm_frames = val
                except (ValueError, TypeError):
                    pass

            return {
                "conf_thresh": self.conf_thresh,
                "pose_conf": self.pose_conf,
                "wrist_dist_thresh": self.wrist_dist_thresh,
                "violence_thresh": self.violence_thresh,
                "low_light_thresh": self.low_light_thresh,
                "confirm_frames": self.confirm_frames,
            }

    def _load_models(self):
        # 1. Zero-DCE
        try:
            self.enhancer = ZeroDCEEnhancer(
                weights_path=self.zero_dce_weights_path,
                device=self.device,
                low_light_threshold=self.low_light_thresh
            )
            self.model_status["zero_dce"] = {
                "name": "Zero-DCE (Low-Light Enhancer)",
                "status": "Loaded",
                "path": self.zero_dce_weights_path,
                "device": self.device
            }
        except Exception as e:
            self.enhancer = None
            self.model_status["zero_dce"] = {
                "name": "Zero-DCE (Low-Light Enhancer)",
                "status": f"Error: {e}",
                "path": self.zero_dce_weights_path,
                "device": self.device
            }

        # 2. YOLOv10-N Weapon Detection
        try:
            self.weapon_model = YOLO(self.weapon_weights_path).to(self.device)
            if self.device == "cuda":
                try:
                    self.weapon_model.model.half()
                except Exception:
                    pass
            self.model_status["yolov10"] = {
                "name": "YOLOv10-N (Weapon Detector)",
                "status": "Loaded",
                "path": self.weapon_weights_path,
                "device": self.device
            }
        except Exception as e:
            self.weapon_model = None
            self.model_status["yolov10"] = {
                "name": "YOLOv10-N (Weapon Detector)",
                "status": f"Error: {e}",
                "path": self.weapon_weights_path,
                "device": self.device
            }

        # 3. YOLOv8 Pose
        try:
            self.pose_model = YOLO(self.pose_weights_path).to(self.device)
            if self.device == "cuda":
                try:
                    self.pose_model.model.half()
                except Exception:
                    pass
            self.model_status["yolov8_pose"] = {
                "name": "YOLOv8-Pose (Human Pose Estimator)",
                "status": "Loaded",
                "path": self.pose_weights_path,
                "device": self.device
            }
        except Exception as e:
            self.pose_model = None
            self.model_status["yolov8_pose"] = {
                "name": "YOLOv8-Pose (Human Pose Estimator)",
                "status": f"Error: {e}",
                "path": self.pose_weights_path,
                "device": self.device
            }

        # 4. Edge Spatio-Temporal SSM Violence Detector
        try:
            self.violence_detector = EdgeSpatioTemporalSSMDetector(
                weights_path=self.violence_weights_path,
                violence_threshold=self.violence_thresh,
                device=self.device
            )
            self.model_status["violence_ssm"] = {
                "name": "Edge Spatio-Temporal SSM (Violence Detector)",
                "status": "Loaded",
                "path": self.violence_weights_path,
                "device": self.device
            }
        except Exception as e:
            self.violence_detector = None
            self.model_status["violence_ssm"] = {
                "name": "Edge Spatio-Temporal SSM (Violence Detector)",
                "status": f"Error: {e}",
                "path": self.violence_weights_path,
                "device": self.device
            }

        # 5. Pre-warmup pass: initialize all CUDA kernels and memory pools
        try:
            dummy = np.zeros((360, 480, 3), dtype=np.uint8)
            with torch.inference_mode():
                if self.enhancer is not None:
                    _ = self.enhancer.enhance(dummy)
                if self.weapon_model is not None:
                    _ = self.weapon_model.predict(dummy, conf=self.conf_thresh, verbose=False, device=self.device)
                if self.pose_model is not None:
                    _ = self.pose_model.predict(dummy, conf=self.pose_conf, verbose=False, device=self.device)
                if self.violence_detector is not None:
                    _ = self.violence_detector.update_and_predict(dummy)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            print(f"[SurveillancePipeline] Model pre-warmup completed on {self.device}. Cold-start latency eliminated.")
        except Exception as e:
            print(f"[SurveillancePipeline] Warmup warning: {e}")

    @staticmethod
    def _calculate_euclidean(pt1, pt2):
        return np.sqrt((pt1[0] - pt2[0])**2 + (pt1[1] - pt2[1])**2)

    def classify_weapon_threats(
        self,
        gun_boxes: List[np.ndarray],
        persons_boxes: List[np.ndarray],
        persons_keypoints: List[np.ndarray],
        wrist_dist_thresh: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        eff_wrist_thresh = wrist_dist_thresh if wrist_dist_thresh is not None else self.wrist_dist_thresh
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

                if p_idx < len(persons_keypoints):
                    kps = persons_keypoints[p_idx]
                    wrists = []
                    # Keypoints 9 (left wrist) and 10 (right wrist) in standard COCO format
                    if len(kps) > 10:
                        if kps[9][2] > 0.25:
                            wrists.append((kps[9][0], kps[9][1]))
                        if kps[10][2] > 0.25:
                            wrists.append((kps[10][0], kps[10][1]))

                    for w in wrists:
                        raw_d = self._calculate_euclidean(w, gun_center)
                        norm_d = raw_d / p_diag
                        if norm_d < min_norm_dist:
                            min_norm_dist = norm_d
                            best_wrist = w
                            best_person = person

            if min_norm_dist <= eff_wrist_thresh:
                status = "WEAPON HELD"
            elif min_norm_dist <= eff_wrist_thresh * 1.5:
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

    def process_frame(
        self,
        frame: np.ndarray,
        camera_name: str = "Camera-01"
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        t_start = time.perf_counter()
        self.frame_idx += 1
        was_enhanced = False
        proc_frame = frame

        # Thread-safe read of active runtime thresholds
        with self._config_lock:
            conf_thresh = self.conf_thresh
            pose_conf = self.pose_conf
            wrist_dist_thresh = self.wrist_dist_thresh
            violence_thresh = self.violence_thresh
            low_light_thresh = self.low_light_thresh
            confirm_frames = self.confirm_frames

        with torch.inference_mode():
            # Step 1: Low-Light Adaptive Enhancement (Zero-DCE)
            # Fast downsampled luminance check (0.02ms)
            if self.enhancer is not None:
                mean_lum = float(np.mean(frame[::4, ::4, 1]))
                if mean_lum < low_light_thresh:
                    proc_frame, was_enhanced = self.enhancer.enhance(frame, force=True)

            # Step 2: Weapon & Person Detection (YOLOv10-N, Every Frame)
            gun_boxes = []
            person_detections = []
            if self.weapon_model is not None:
                w_res = self.weapon_model.predict(proc_frame, conf=conf_thresh, verbose=False, device=self.device)
                for r in w_res:
                    for box in r.boxes.data.cpu().numpy():
                        cls_id = int(box[5])
                        cls_name = self.weapon_model.names.get(cls_id, "").lower()
                        if "gun" in cls_name or "weapon" in cls_name or len(self.weapon_model.names) == 1:
                            gun_boxes.append(box)
                        elif "person" in cls_name:
                            person_detections.append(box)

            # Step 3: Human Pose Estimation (YOLOv8-Pose, Multi-Rate: every 2nd frame or on new weapon)
            force_pose = len(gun_boxes) > 0 and len(self.cached_persons_boxes) == 0
            if (self.frame_idx % 2 == 0) or force_pose or (len(self.cached_persons_boxes) == 0):
                persons_boxes = []
                persons_kps = []
                if self.pose_model is not None:
                    p_res = self.pose_model.predict(proc_frame, conf=pose_conf, verbose=False, device=self.device)
                    for r in p_res:
                        if r.keypoints is not None:
                            boxes = r.boxes.data.cpu().numpy()
                            kps = r.keypoints.data.cpu().numpy()
                            for b, k in zip(boxes, kps):
                                persons_boxes.append(b)
                                persons_kps.append(k)
                self.cached_persons_boxes = persons_boxes
                self.cached_persons_kps = persons_kps
            else:
                persons_boxes = self.cached_persons_boxes
                persons_kps = self.cached_persons_kps

            # Step 4: Contextual Pose-Gated Weapon Validation (Every Frame)
            threats = self.classify_weapon_threats(gun_boxes, persons_boxes, persons_kps, wrist_dist_thresh=wrist_dist_thresh)
            is_held = any(t['status'] == "WEAPON HELD" for t in threats)
            if is_held:
                self.consecutive_threat_frames += 1
            else:
                self.consecutive_threat_frames = max(0, self.consecutive_threat_frames - 1)

            confirmed_weapon_threat = self.consecutive_threat_frames >= confirm_frames

            # Step 5: Violence Detection (Edge Spatio-Temporal SSM, Multi-Rate: every 2nd frame)
            if self.frame_idx % 2 == 0 or self.frame_idx <= 4:
                is_violent, violence_score, violence_status = False, 0.0, "NORMAL"
                if self.violence_detector is not None:
                    primary_kps = persons_kps[0] if len(persons_kps) > 0 else None
                    is_violent, violence_score, violence_status = self.violence_detector.update_and_predict(proc_frame, primary_kps)
                self.cached_violence = (is_violent, violence_score, violence_status)
            else:
                is_violent, violence_score, violence_status = self.cached_violence

            # Step 6: Automated Incident Alerting
            alert_triggered = False
            latest_alert = None
            if confirmed_weapon_threat:
                norm_d = float(threats[0]['norm_dist']) if threats and threats[0]['norm_dist'] != -1 else 0.0
                inc = self.alert_system.trigger_alert(
                    threat_type="CONFIRMED_WEAPON_HELD",
                    frame=proc_frame,
                    confidence=max(0.5, 1.0 - norm_d),
                    details={
                        "camera_source": camera_name,
                        "norm_distance": round(norm_d, 3),
                        "consecutive_frames": self.consecutive_threat_frames,
                        "low_light_enhanced": was_enhanced
                    }
                )
                if inc:
                    alert_triggered = True
                    latest_alert = inc

            if is_violent:
                inc = self.alert_system.trigger_alert(
                    threat_type="VIOLENCE_DETECTED",
                    frame=proc_frame,
                    confidence=violence_score,
                    details={
                        "camera_source": camera_name,
                        "violence_score": round(violence_score, 3),
                        "low_light_enhanced": was_enhanced
                    }
                )
                if inc:
                    alert_triggered = True
                    latest_alert = inc

            # Step 7: Visual Overlay Annotations (on BGR frame directly)
            draw_frame = proc_frame.copy()

            # Draw persons
            for person in persons_boxes:
                px1, py1, px2, py2 = map(int, person[:4])
                cv2.rectangle(draw_frame, (px1, py1), (px2, py2), (255, 165, 0), 2)
                cv2.putText(draw_frame, f"Person {person[4]:.2f}", (px1, py1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 2)

            # Draw skeletons and wrist keypoints
            for kps in persons_kps:
                for idx, pt in enumerate(kps):
                    x, y, conf = int(pt[0]), int(pt[1]), pt[2]
                    if conf > 0.3:
                        # Highlight wrists (9, 10) in bright cyan
                        if idx in (9, 10):
                            cv2.circle(draw_frame, (x, y), 6, (255, 255, 0), -1)
                            cv2.circle(draw_frame, (x, y), 8, (0, 255, 255), 2)
                        else:
                            cv2.circle(draw_frame, (x, y), 3, (0, 255, 0), -1)

            # Draw weapon threats
            for t in threats:
                gx1, gy1, gx2, gy2 = map(int, t['gun_box'][:4])
                color = (0, 0, 255) if t['status'] == "WEAPON HELD" else ((0, 255, 255) if t['status'] == "POSSIBLE THREAT" else (0, 255, 0))
                cv2.rectangle(draw_frame, (gx1, gy1), (gx2, gy2), color, 2)
                cv2.putText(draw_frame, f"GUN {t['gun_box'][4]:.2f} - {t['status']}", (gx1, gy1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

                if t['norm_dist'] != -1:
                    cv2.putText(draw_frame, f"Wrist Dist: {t['norm_dist']:.2f}", (gx1, gy1 - 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

                if t['wrist'] is not None:
                    wx, wy = int(t['wrist'][0]), int(t['wrist'][1])
                    gcx, gcy = int(t['gun_center'][0]), int(t['gun_center'][1])
                    cv2.line(draw_frame, (wx, wy), (gcx, gcy), color, 2, cv2.LINE_AA)

            # Draw threat banners
            y_banner = 40
            if confirmed_weapon_threat:
                cv2.rectangle(draw_frame, (10, 10), (550, 50), (0, 0, 200), -1)
                cv2.putText(draw_frame, "ALERT: CONFIRMED WEAPON PROXIMITY!", (20, 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
                y_banner += 50

            if is_violent:
                cv2.rectangle(draw_frame, (10, y_banner - 30), (550, y_banner + 10), (0, 0, 200), -1)
                cv2.putText(draw_frame, f"ALERT: VIOLENCE DETECTED ({violence_score:.2f})", (20, y_banner - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

            # Directly encode JPEG Base64 from BGR draw_frame
            success, buf = cv2.imencode('.jpg', draw_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            b64_url = f"data:image/jpeg;base64,{base64.b64encode(buf).decode('ascii')}" if success else None

            # Accurate rolling telemetry
            frame_latency = (time.perf_counter() - t_start) * 1000.0
            self.latency_window.append(frame_latency)
            avg_latency = float(np.mean(self.latency_window))
            fps = round(1000.0 / avg_latency, 1) if avg_latency > 0 else 0.0

            # GPU VRAM measurement
            gpu_mem_mb = 0.0
            if torch.cuda.is_available():
                gpu_mem_mb = torch.cuda.memory_allocated() / (1024 ** 2)

            telemetry = {
                "fps": fps,
                "latency_ms": round(avg_latency, 1),
                "instant_latency_ms": round(frame_latency, 1),
                "people_count": len(persons_boxes),
                "weapon_count": len(gun_boxes),
                "threat_status": "CONFIRMED_WEAPON_HELD" if confirmed_weapon_threat else ("VIOLENCE" if is_violent else ("POSSIBLE_THREAT" if any(t['status'] == "POSSIBLE THREAT" for t in threats) else "NORMAL")),
                "violence_score": round(violence_score, 3),
                "violence_status": violence_status,
                "zero_dce_active": was_enhanced,
                "gpu_vram_mb": round(gpu_mem_mb, 1),
                "confirmed_weapon": confirmed_weapon_threat,
                "is_violent": is_violent,
                "latest_alert": latest_alert,
                "b64_url": b64_url
            }

            # Convert BGR to RGB for web display
            annotated_rgb = cv2.cvtColor(draw_frame, cv2.COLOR_BGR2RGB)
            return annotated_rgb, telemetry


class VideoWorker:
    """
    Managed background capture worker.
    Runs video capture & AI inference in a background thread to prevent UI freezing.
    """
    def __init__(self):
        self.pipeline: Optional[SurveillancePipeline] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.thread: Optional[threading.Thread] = None

        self.is_running = False
        self.is_paused = False
        self.current_source: Any = None
        self.camera_name: str = "Camera-01"

        self.latest_frame: Optional[np.ndarray] = None
        self.latest_b64: Optional[str] = None
        self.latest_telemetry: Dict[str, Any] = {
            "fps": 0.0,
            "latency_ms": 0.0,
            "people_count": 0,
            "weapon_count": 0,
            "threat_status": "NORMAL",
            "violence_score": 0.0,
            "violence_status": "NORMAL",
            "zero_dce_active": False,
            "gpu_vram_mb": 0.0,
            "processed_frames": 0,
            "status": "OFFLINE",
            "error_message": None
        }
        self.processed_frames = 0
        self.error_message: Optional[str] = None
        self.lock = threading.Lock()

    def get_pipeline(self) -> SurveillancePipeline:
        if self.pipeline is None:
            self.pipeline = SurveillancePipeline()
        return self.pipeline

    def update_thresholds(self, **kwargs) -> Dict[str, Any]:
        """Convenience method delegating to the underlying pipeline instance."""
        return self.get_pipeline().update_thresholds(**kwargs)

    def start(self, source: Any, camera_name: str = "Camera-01") -> bool:
        self.stop()
        self.error_message = None

        pipeline = self.get_pipeline()
        
        # Resolve source properly
        if isinstance(source, str) and not source.isdigit():
            # Check file existence for local paths
            if not source.startswith(("rtsp://", "http://", "https://")):
                resolved_p = Path(source).resolve()
                if not resolved_p.exists():
                    self.error_message = f"Video file not found: {source}"
                    print(f"[VideoWorker] {self.error_message}")
                    return False
                src = str(resolved_p)
            else:
                src = source
        else:
            src = int(source)

        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            self.error_message = f"Failed to open video source: {source}"
            print(f"[VideoWorker] {self.error_message}")
            return False

        # Verify decoder by reading first frame
        ret, test_frame = cap.read()
        if not ret or test_frame is None or test_frame.size == 0:
            self.error_message = f"Video opened but failed to read initial frame from: {source}"
            print(f"[VideoWorker] {self.error_message}")
            cap.release()
            return False

        # Rewind to start
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # Reset pipeline state cleanly
        pipeline.frame_idx = 0
        pipeline.latency_window.clear()
        pipeline.consecutive_threat_frames = 0
        pipeline.cached_persons_boxes = []
        pipeline.cached_persons_kps = []
        pipeline.cached_violence = (False, 0.0, "NORMAL")
        if pipeline.violence_detector is not None:
            pipeline.violence_detector.feature_buffer.clear()
            pipeline.violence_detector.prev_gray = None
            pipeline.violence_detector.prev_keypoints = None

        self.cap = cap
        self.current_source = src
        self.camera_name = camera_name
        self.is_running = True
        self.is_paused = False
        self.processed_frames = 0
        self.latest_frame = None
        self.latest_b64 = None

        self.thread = threading.Thread(target=self._worker_loop, daemon=True, name="SurveillanceWorkerThread")
        self.thread.start()
        print(f"[VideoWorker] Started background inference worker on source: {source}")
        return True

    def stop(self):
        self.is_running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        with self.lock:
            self.latest_telemetry["status"] = "OFFLINE"
        print("[VideoWorker] Stopped video worker and released capture.")

    def pause(self):
        self.is_paused = True

    def resume(self):
        self.is_paused = False

    def _worker_loop(self):
        pipeline = self.get_pipeline()
        while self.is_running:
            try:
                if self.is_paused:
                    time.sleep(0.05)
                    continue

                if not self.cap or not self.cap.isOpened():
                    self.error_message = "Capture stream is not open."
                    break

                ret, frame = self.cap.read()
                if not ret or frame is None or frame.size == 0:
                    # Loop video files if local path
                    if isinstance(self.current_source, str) and os.path.exists(self.current_source):
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, frame = self.cap.read()
                        if not ret or frame is None or frame.size == 0:
                            # Re-open capture to ensure seamless loop
                            try:
                                self.cap.release()
                            except Exception:
                                pass
                            self.cap = cv2.VideoCapture(self.current_source)
                            ret, frame = self.cap.read()

                    if not ret or frame is None or frame.size == 0:
                        print("[VideoWorker] Stream ended or frame unavailable.")
                        break

                annotated_rgb, telemetry = pipeline.process_frame(frame, camera_name=self.camera_name)
                
                # Fetch pre-encoded base64 data URI directly from telemetry (eliminates duplicate color conversions)
                b64_url = telemetry.get("b64_url")
                if b64_url is None:
                    draw_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
                    success, buf = cv2.imencode('.jpg', draw_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    b64_url = f"data:image/jpeg;base64,{base64.b64encode(buf).decode('ascii')}" if success else None

                self.processed_frames += 1
                telemetry["processed_frames"] = self.processed_frames
                telemetry["status"] = "ONLINE"
                telemetry["error_message"] = None

                with self.lock:
                    self.latest_frame = annotated_rgb
                    self.latest_b64 = b64_url
                    self.latest_telemetry = telemetry
                    self.error_message = None

                # Yield brief time to prevent CPU starvation
                time.sleep(0.002)

            except Exception as e:
                err_str = f"Worker loop error: {str(e)}"
                print(f"[VideoWorker] {err_str}")
                traceback.print_exc()
                with self.lock:
                    self.error_message = err_str
                    self.latest_telemetry["status"] = "ERROR"
                    self.latest_telemetry["error_message"] = err_str
                time.sleep(0.1)

        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self.is_running = False
        with self.lock:
            if not self.error_message:
                self.latest_telemetry["status"] = "OFFLINE"
        print("[VideoWorker] Worker thread finished.")


# Global singleton instance
_worker_instance: Optional[VideoWorker] = None

def get_surveillance_worker() -> VideoWorker:
    global _worker_instance
    if _worker_instance is None:
        _worker_instance = VideoWorker()
    return _worker_instance

