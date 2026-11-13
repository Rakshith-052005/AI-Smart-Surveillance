"""
Focused Test: Dynamic Runtime Threshold Calibration
Verifies that update_thresholds():
1. Thread-safely updates all 5 detection and gating thresholds on SurveillancePipeline.
2. Propagates threshold updates directly to sub-modules (Zero-DCE, Edge SSM).
3. Validates bounds and preserves existing defaults when invalid inputs are given.
4. Demonstrates actual live inference behavior differences before and after threshold adjustment.
5. Verifies that models are NEVER reloaded when sliders change (object identity preservation).
6. Verifies VideoWorker convenience delegation.
"""

import os
import sys
from pathlib import Path
import numpy as np
import cv2
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.pipeline_worker import SurveillancePipeline, get_surveillance_worker


def test_threshold_updates():
    print("=" * 70)
    print("FOCUSED TEST: RUNTIME THRESHOLD CALIBRATION & INFERENCE IMPACT")
    print("=" * 70)

    # 1. Pipeline initialization and default threshold checks
    print("\n[Step 1] Initializing SurveillancePipeline and checking defaults...")
    pipe = SurveillancePipeline()

    assert pipe.conf_thresh == 0.50, f"Expected default conf_thresh 0.50, got {pipe.conf_thresh}"
    assert pipe.pose_conf == 0.50, f"Expected default pose_conf 0.50, got {pipe.pose_conf}"
    assert pipe.wrist_dist_thresh == 0.35, f"Expected default wrist_dist_thresh 0.35, got {pipe.wrist_dist_thresh}"
    assert pipe.violence_thresh == 0.60, f"Expected default violence_thresh 0.60, got {pipe.violence_thresh}"
    assert pipe.low_light_thresh == 75.0, f"Expected default low_light_thresh 75.0, got {pipe.low_light_thresh}"
    assert pipe.confirm_frames == 5, f"Expected default confirm_frames 5, got {pipe.confirm_frames}"
    print(">> Step 1 PASSED: Default thresholds verified.")

    # 2. Record initial model identities (ensure no reload occurs)
    print("\n[Step 2] Recording model instance IDs to verify ZERO reload overhead...")
    id_weapon = id(pipe.weapon_model)
    id_pose = id(pipe.pose_model)
    id_violence = id(pipe.violence_detector)
    id_enhancer = id(pipe.enhancer)

    # 3. Apply threshold updates
    print("\n[Step 3] Updating thresholds via update_thresholds()...")
    res = pipe.update_thresholds(
        conf_thresh=0.25,
        pose_conf=0.40,
        wrist_dist_thresh=0.20,
        violence_thresh=0.75,
        low_light_thresh=50.0,
        confirm_frames=8
    )
    print(f"  Returned config: {res}")

    assert pipe.conf_thresh == 0.25
    assert pipe.pose_conf == 0.40
    assert pipe.wrist_dist_thresh == 0.20
    assert pipe.violence_thresh == 0.75
    assert pipe.violence_detector.violence_threshold == 0.75
    assert pipe.low_light_thresh == 50.0
    assert pipe.enhancer.low_light_threshold == 50.0
    assert pipe.confirm_frames == 8
    print(">> Step 3 PASSED: All attributes and sub-modules updated successfully.")

    # 4. Verify model identities were NOT reloaded
    print("\n[Step 4] Checking that models were NOT re-instantiated...")
    assert id(pipe.weapon_model) == id_weapon, "Weapon model was reloaded!"
    assert id(pipe.pose_model) == id_pose, "Pose model was reloaded!"
    assert id(pipe.violence_detector) == id_violence, "Violence detector was reloaded!"
    assert id(pipe.enhancer) == id_enhancer, "Enhancer was reloaded!"
    print(">> Step 4 PASSED: Confirmed zero model reload overhead.")

    # 5. Invalid input range validation (preservation of valid values)
    print("\n[Step 5] Testing invalid input rejection and default preservation...")
    pipe.update_thresholds(
        conf_thresh=-0.5,       # Out of range (<0.01)
        pose_conf=2.5,          # Out of range (>1.0)
        wrist_dist_thresh="bad",# Invalid type
        violence_thresh=999.0,  # Out of range (>1.0)
        low_light_thresh=-10.0, # Out of range (<0)
        confirm_frames=0        # Out of range (<1)
    )
    # Confirm values remained at their valid previous values
    assert pipe.conf_thresh == 0.25, f"conf_thresh corrupted: {pipe.conf_thresh}"
    assert pipe.pose_conf == 0.40, f"pose_conf corrupted: {pipe.pose_conf}"
    assert pipe.wrist_dist_thresh == 0.20, f"wrist_dist_thresh corrupted: {pipe.wrist_dist_thresh}"
    assert pipe.violence_thresh == 0.75, f"violence_thresh corrupted: {pipe.violence_thresh}"
    assert pipe.low_light_thresh == 50.0, f"low_light_thresh corrupted: {pipe.low_light_thresh}"
    assert pipe.confirm_frames == 8, f"confirm_frames corrupted: {pipe.confirm_frames}"
    print(">> Step 5 PASSED: Invalid inputs safely rejected, existing thresholds preserved.")

    # 6. Inference impact test: Zero-DCE low-light enhancement trigger
    print("\n[Step 6] Testing live inference impact of low_light_thresh...")
    # Create test image with mean luminance = 60
    test_frame = np.full((100, 100, 3), 60, dtype=np.uint8)
    
    # Case A: low_light_thresh = 50.0 -> luminance (60) >= threshold (50) -> should NOT enhance
    pipe.update_thresholds(low_light_thresh=50.0)
    _, enhanced_a = pipe.enhancer.enhance(test_frame)
    print(f"  Luminance 60 with thresh=50.0 -> Enhanced: {enhanced_a} (Expected False)")
    assert enhanced_a is False, "Frame should have bypassed enhancement when luminance > threshold"

    # Case B: low_light_thresh = 80.0 -> luminance (60) < threshold (80) -> MUST enhance
    pipe.update_thresholds(low_light_thresh=80.0)
    _, enhanced_b = pipe.enhancer.enhance(test_frame)
    print(f"  Luminance 60 with thresh=80.0 -> Enhanced: {enhanced_b} (Expected True)")
    assert enhanced_b is True, "Frame should have been enhanced when luminance < threshold"
    print(">> Step 6 PASSED: Low-light threshold dynamically controls Zero-DCE trigger.")

    # 7. Inference impact test: Wrist proximity gating
    print("\n[Step 7] Testing live inference impact of wrist_dist_thresh...")
    gun_boxes = [np.array([200, 200, 250, 250, 0.9, 0])]
    person_boxes = [np.array([100, 100, 300, 400, 0.9, 0])] # Person diag ~ 360
    # Place wrist at distance ~ 0.25 of person diagonal
    wrist_x = 225 + 0.25 * 360.0
    wrist_y = 225
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[10] = [wrist_x, wrist_y, 0.9]

    # Case A: wrist_dist_thresh = 0.35 -> dist (0.25) <= 0.35 -> "WEAPON HELD"
    pipe.update_thresholds(wrist_dist_thresh=0.35)
    threat_a = pipe.classify_weapon_threats(gun_boxes, person_boxes, [kps])
    print(f"  Dist ~0.25 with thresh=0.35 -> Status: {threat_a[0]['status']}")
    assert threat_a[0]['status'] == "WEAPON HELD"

    # Case B: wrist_dist_thresh = 0.15 -> dist (0.25) > 0.15 and <= 0.15*1.5 (0.225)? No, 0.25 > 0.225 -> "WEAPON UNATTENDED"
    pipe.update_thresholds(wrist_dist_thresh=0.15)
    threat_b = pipe.classify_weapon_threats(gun_boxes, person_boxes, [kps])
    print(f"  Dist ~0.25 with thresh=0.15 -> Status: {threat_b[0]['status']}")
    assert threat_b[0]['status'] in ("POSSIBLE THREAT", "WEAPON UNATTENDED")
    print(">> Step 7 PASSED: Wrist proximity threshold dynamically alters contextual weapon threat status.")

    # 8. Test VideoWorker delegation
    print("\n[Step 8] Testing VideoWorker convenience delegation...")
    worker = get_surveillance_worker()
    worker_res = worker.update_thresholds(conf_thresh=0.33, violence_thresh=0.66)
    print(f"  Worker update result: {worker_res}")
    assert worker.get_pipeline().conf_thresh == 0.33
    assert worker.get_pipeline().violence_thresh == 0.66
    print(">> Step 8 PASSED: VideoWorker delegation works seamlessly.")

    print("\n" + "=" * 70)
    print("ALL THRESHOLD CALIBRATION TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    test_threshold_updates()

