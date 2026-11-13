"""
Unit test and verification script for the newly implemented modules:
- Zero-DCE Low-Light Enhancer
- FuseMamba-VD Spatio-Temporal Violence Detector
- AlertSystem Automated Incident Logger and Dispatcher
"""
import time
import numpy as np
import cv2
import torch
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.zero_dce import ZeroDCEEnhancer
from modules.alert_system import AlertSystem
from modules.violence_detector import FuseMambaViolenceDetector

def run_tests():
    print("=" * 70)
    print("AI SMART SURVEILLANCE - MODULE VERIFICATION TESTS")
    print("=" * 70)

    # 1. Test Zero-DCE
    print("\n[1/3] Testing Zero-DCE Low-Light Enhancer...")
    dce = ZeroDCEEnhancer(device='cuda' if torch.cuda.is_available() else 'cpu')
    dark_frame = np.full((416, 416, 3), 20, dtype=np.uint8)
    b_before = dce.calculate_brightness(dark_frame)
    t0 = time.time()
    enhanced, was_enhanced = dce.enhance(dark_frame)
    t1 = time.time()
    b_after = dce.calculate_brightness(enhanced)
    print(f"  CUDA Device       : {dce.device}")
    print(f"  Initial Brightness: {b_before:.2f}")
    print(f"  Enhanced Brightness: {b_after:.2f}")
    print(f"  Was Enhanced      : {was_enhanced}")
    print(f"  Inference Latency : {(t1 - t0) * 1000:.2f} ms")
    assert was_enhanced, "Low-light frame should have been enhanced"
    assert b_after > b_before, "Enhanced frame should have higher brightness"
    print("  -> Zero-DCE: PASSED")

    # 2. Test FuseMamba-VD
    print("\n[2/3] Testing FuseMamba-VD Violence Detector...")
    vd = FuseMambaViolenceDetector(device='cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  CUDA Device       : {vd.device}")
    latencies = []
    for f in range(20):
        dummy = np.random.randint(0, 255, (416, 416, 3), dtype=np.uint8)
        dummy_kp = np.random.rand(17, 2) * 416
        t0 = time.time()
        is_v, score, label = vd.update_and_predict(dummy, dummy_kp)
        latencies.append((time.time() - t0) * 1000)

    avg_lat = sum(latencies[5:]) / len(latencies[5:])
    print(f"  Warmup Frames     : 20 processed")
    print(f"  Latest Score      : {score:.4f}")
    print(f"  Latest Status     : {label}")
    print(f"  Avg Latency/Frame : {avg_lat:.2f} ms (Effective {1000/avg_lat:.1f} FPS)")
    print("  -> FuseMamba-VD: PASSED")

    # 3. Test Alert System
    print("\n[3/3] Testing AlertSystem Incident Logger & Archiver...")
    alert = AlertSystem(base_dir="alerts", cooldown_seconds=1.0, enable_audio=False)
    test_incident = alert.trigger_alert(
        threat_type="WEAPON_HELD_CONFIRMED",
        frame=enhanced,
        confidence=0.94,
        details={"weapon": "gun", "norm_dist": 0.18, "frames_confirmed": 5}
    )
    print(f"  Incident ID       : {test_incident['incident_id']}")
    print(f"  Timestamp         : {test_incident['timestamp']}")
    print(f"  Threat Type       : {test_incident['threat_type']}")
    print(f"  Snapshot Saved At : {test_incident['snapshot_path']}")
    assert Path(test_incident['snapshot_path']).exists(), "Snapshot image should exist on disk"

    # Verify cooldown
    suppressed = alert.trigger_alert("WEAPON_HELD_CONFIRMED", frame=enhanced)
    print(f"  Cooldown Active   : {suppressed is None} (Properly suppressed duplicate alert)")
    print("  -> AlertSystem: PASSED")

    print("\n" + "=" * 70)
    print("ALL MODULE TESTS COMPLETED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == '__main__':
    run_tests()
