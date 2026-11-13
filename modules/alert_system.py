import os
import csv
import json
import time
import datetime
import threading
from pathlib import Path
from typing import Optional, Dict, Any
import cv2
import numpy as np


def _json_serial(obj):
    """JSON serializer for objects not serializable by default json code"""
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)

class AlertSystem:
    """
    Automated Surveillance Alert & Incident Logging System.
    Features:
    - Incident snapshot archiving
    - Structured logging (JSON Lines + CSV)
    - Anti-flood cooldown rate limiting
    - Asynchronous non-blocking audio alerts (Windows winsound / cross-platform fallback)
    - Optional HTTP webhook dispatch
    """
    def __init__(
        self,
        base_dir: str = "alerts",
        cooldown_seconds: float = 4.0,
        enable_audio: bool = True,
        webhook_url: Optional[str] = None
    ):
        self.base_dir = Path(base_dir)
        self.snapshots_dir = self.base_dir / "snapshots"
        self.log_json = self.base_dir / "incidents.json"
        self.log_csv = self.base_dir / "incidents.csv"
        self.cooldown_seconds = cooldown_seconds
        self.enable_audio = enable_audio
        self.webhook_url = webhook_url

        self._last_alert_times: Dict[str, float] = {}
        self._lock = threading.Lock()

        # Initialize directories and CSV header
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self._init_csv()

    def _init_csv(self):
        if not self.log_csv.exists():
            with open(self.log_csv, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "incident_id",
                    "timestamp",
                    "threat_type",
                    "confidence",
                    "details",
                    "snapshot_path"
                ])

    def _play_audio_tone(self):
        """Asynchronously plays an alert chime without blocking video inference."""
        def _beep():
            try:
                import winsound
                # 1500 Hz for 250ms
                winsound.Beep(1500, 250)
            except Exception:
                pass
        threading.Thread(target=_beep, daemon=True).start()

    def _dispatch_webhook(self, payload: Dict[str, Any]):
        """Asynchronously posts incident payload to configured webhook."""
        if not self.webhook_url:
            return

        def _post():
            try:
                import requests
                requests.post(self.webhook_url, json=payload, timeout=2.0)
            except Exception as e:
                print(f"[AlertSystem] Webhook delivery failed: {e}")
        threading.Thread(target=_post, daemon=True).start()

    def trigger_alert(
        self,
        threat_type: str,
        frame: Optional[np.ndarray] = None,
        confidence: float = 1.0,
        details: Optional[Dict[str, Any]] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Triggers an alert if cooldown period has elapsed.
        Returns the incident dictionary if triggered, else None.
        """
        current_time = time.time()
        with self._lock:
            last_time = self._last_alert_times.get(threat_type, 0.0)
            if current_time - last_time < self.cooldown_seconds:
                return None  # Under cooldown
            self._last_alert_times[threat_type] = current_time

        now = datetime.datetime.now()
        timestamp_str = now.strftime("%Y-%m-%d %H:%M:%S")
        file_time_str = now.strftime("%Y%m%d_%H%M%S_%f")[:19]
        incident_id = f"INC-{file_time_str}"

        # 1. Save snapshot
        snapshot_rel_path = ""
        if frame is not None:
            snapshot_filename = f"{threat_type.lower()}_{file_time_str}.jpg"
            snapshot_full_path = self.snapshots_dir / snapshot_filename
            cv2.imwrite(str(snapshot_full_path), frame)
            snapshot_rel_path = str(snapshot_full_path.relative_to(self.base_dir.parent))

        # 2. Build incident record
        incident_data = {
            "incident_id": incident_id,
            "timestamp": timestamp_str,
            "threat_type": threat_type,
            "confidence": round(float(confidence), 3),
            "details": details or {},
            "snapshot_path": snapshot_rel_path
        }

        # 3. Append to JSON Lines
        with open(self.log_json, mode="a", encoding="utf-8") as jf:
            jf.write(json.dumps(incident_data, default=_json_serial) + "\n")

        # 4. Append to CSV
        with open(self.log_csv, mode="a", newline="", encoding="utf-8") as cf:
            writer = csv.writer(cf)
            writer.writerow([
                incident_id,
                timestamp_str,
                threat_type,
                round(float(confidence), 3),
                json.dumps(details or {}, default=_json_serial),
                snapshot_rel_path
            ])

        # 4b. Sync to SQLite database
        try:
            from dashboard.db import insert_incident
            cam = (details or {}).get("camera_source", "Camera-01") if isinstance(details, dict) else "Camera-01"
            insert_incident(
                incident_id=incident_id,
                threat_type=threat_type,
                confidence=confidence,
                camera_source=cam,
                details=details,
                snapshot_path=snapshot_rel_path
            )
        except Exception as e:
            pass

        # 5. Play audio alert
        if self.enable_audio:
            self._play_audio_tone()

        # 6. Webhook dispatch
        self._dispatch_webhook(incident_data)

        print(f"\n[ALERT TRIGGERED] >>> ID: {incident_id} | Type: {threat_type} | Conf: {confidence:.2f}")
        return incident_data

    def get_recent_incidents(self, limit: int = 10) -> list[Dict[str, Any]]:
        """Reads recent incidents from JSON log."""
        if not self.log_json.exists():
            return []
        incidents = []
        with open(self.log_json, mode="r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    incidents.append(json.loads(line))
        return incidents[-limit:]

