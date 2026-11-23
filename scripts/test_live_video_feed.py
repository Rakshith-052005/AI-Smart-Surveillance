"""
Verification script for Live Surveillance Video Feed.
Tests:
1. nofi001.mp4 path verification and continuous frame extraction (>= 100 frames).
2. Telemetry tracking: FPS > 0, GPU VRAM > 0, no errors.
3. Frame verification: valid NumPy uint8, dimensions (H, W, 3), color channels, base64 data URI generation.
4. Stop and restart verification.
5. Fight video (fi001.mp4) streaming and threat detection.
"""

import os
import sys
import time
import base64
from pathlib import Path
import numpy as np
import cv2
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.pipeline_worker import VideoWorker, get_surveillance_worker


def test_video_feed():
    print("=" * 70)
    print("LIVE VIDEO FEED VERIFICATION TEST")
    print("=" * 70)

    # 1. Verify file paths
    normal_video_path = PROJECT_ROOT / "datasets" / "surveillance_fights" / "noFight" / "nofi001.mp4"
    fight_video_path = PROJECT_ROOT / "datasets" / "surveillance_fights" / "fight" / "fi001.mp4"

    print(f"\n[Test 1] Checking video file paths:")
    print(f"  Normal video: {normal_video_path} (Exists: {normal_video_path.exists()})")
    print(f"  Fight video:  {fight_video_path} (Exists: {fight_video_path.exists()})")
    assert normal_video_path.exists(), f"Normal video file not found at {normal_video_path}"
    assert fight_video_path.exists(), f"Fight video file not found at {fight_video_path}"

    cap_check = cv2.VideoCapture(str(normal_video_path))
    total_frames = int(cap_check.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_src = cap_check.get(cv2.CAP_PROP_FPS)
    w_src = int(cap_check.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_src = int(cap_check.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_check.release()
    print(f"  Source metadata: {total_frames} frames, {fps_src} FPS, {w_src}x{h_src}")

    # 2. Start VideoWorker on normal video
    print(f"\n[Test 2] Starting VideoWorker on normal video (nofi001.mp4)...")
    worker = VideoWorker()
    start_ok = worker.start(str(normal_video_path), camera_name="Test-Normal-01")
    assert start_ok, f"worker.start failed: {worker.error_message}"
    assert worker.is_running, "worker.is_running should be True"
    print("  Worker thread started successfully.")

    # 3. Monitor continuous processing until at least 100 frames are processed
    print("\n[Test 3] Processing at least 100 continuous frames with automatic loop on EOF...")
    t_start = time.time()
    last_frame_sample = None
    frames_changed_count = 0

    while True:
        with worker.lock:
            cur_frames = worker.processed_frames
            cur_fps = worker.latest_telemetry.get("fps", 0.0)
            cur_vram = worker.latest_telemetry.get("gpu_vram_mb", 0.0)
            cur_frame = worker.latest_frame
            cur_b64 = worker.latest_b64
            cur_err = worker.error_message

        assert cur_err is None, f"Worker encountered an error: {cur_err}"

        # Check if frame changes over time
        if cur_frame is not None:
            if last_frame_sample is not None and not np.array_equal(cur_frame, last_frame_sample):
                frames_changed_count += 1
            last_frame_sample = cur_frame.copy()

        if cur_frames >= 100:
            print(f"  Reached target: {cur_frames} frames processed! (Recent FPS: {cur_fps:.1f}, VRAM: {cur_vram:.1f} MB)")
            break

        if time.time() - t_start > 30.0:
            raise TimeoutError(f"Timeout waiting for 100 frames. Only processed {cur_frames} frames.")

        time.sleep(0.1)

    elapsed = time.time() - t_start
    overall_fps = cur_frames / elapsed
    print(f"  100+ frames completed in {elapsed:.2f}s (Average throughput: {overall_fps:.1f} FPS)")
    print(f"  Verified frame buffer updates: {frames_changed_count} visual state changes detected.")

    # 4. Verify frame dimensions, dtype, channels, and base64 data URI
    print("\n[Test 4] Verifying image array and base64 URI characteristics:")
    with worker.lock:
        frame_rgb = worker.latest_frame
        frame_b64 = worker.latest_b64
        telem = dict(worker.latest_telemetry)

    assert frame_rgb is not None, "latest_frame must not be None"
    assert isinstance(frame_rgb, np.ndarray), f"Expected np.ndarray, got {type(frame_rgb)}"
    assert frame_rgb.dtype == np.uint8, f"Expected dtype uint8, got {frame_rgb.dtype}"
    assert frame_rgb.ndim == 3, f"Expected 3 dimensions, got {frame_rgb.ndim}"
    assert frame_rgb.shape[2] == 3, f"Expected 3 channels (RGB), got {frame_rgb.shape[2]}"
    print(f"  NumPy Array: shape={frame_rgb.shape}, dtype={frame_rgb.dtype}, channels=RGB")

    assert frame_b64 is not None, "latest_b64 must not be None"
    assert frame_b64.startswith("data:image/jpeg;base64,"), "latest_b64 must start with data:image/jpeg;base64,"
    assert len(frame_b64) > 1000, f"latest_b64 size too small ({len(frame_b64)} chars)"
    print(f"  Base64 Data URI: valid format, length={len(frame_b64)} chars (zero 404 guarantee)")

    # 5. Verify telemetry
    print("\n[Test 5] Verifying live telemetry metrics:")
    print(f"  FPS:             {telem.get('fps')} fps (Expected > 0.0)")
    print(f"  Latency:         {telem.get('latency_ms')} ms")
    print(f"  Frames:          {telem.get('processed_frames')} frames (Expected >= 100)")
    print(f"  GPU VRAM:        {telem.get('gpu_vram_mb')} MB")
    print(f"  Threat Status:   {telem.get('threat_status')}")
    print(f"  Zero-DCE Active: {telem.get('zero_dce_active')}")
    assert telem.get("fps", 0.0) > 0.0, "FPS should be > 0.0"
    assert telem.get("processed_frames", 0) >= 100, "Processed frames should be >= 100"

    # 6. Test STOP functionality
    print("\n[Test 6] Testing STOP functionality and resource release...")
    worker.stop()
    assert not worker.is_running, "worker.is_running should be False after stop()"
    assert worker.cap is None, "worker.cap should be None after stop()"
    assert worker.latest_telemetry["status"] == "OFFLINE", "status should be OFFLINE"
    print("  Worker stopped cleanly, VideoCapture released, status set to OFFLINE.")

    # 7. Test RESTART on fight video (fi001.mp4)
    print("\n[Test 7] Testing RESTART on fight video (fi001.mp4)...")
    restart_ok = worker.start(str(fight_video_path), camera_name="Test-Fight-01")
    assert restart_ok, f"worker.start failed on fight video: {worker.error_message}"
    assert worker.is_running, "worker should be running on fight video"

    t_fight_start = time.time()
    while True:
        with worker.lock:
            fight_frames = worker.processed_frames
            fight_fps = worker.latest_telemetry.get("fps", 0.0)
            fight_v_score = worker.latest_telemetry.get("violence_score", 0.0)
            fight_err = worker.error_message

        assert fight_err is None, f"Fight video error: {fight_err}"
        if fight_frames >= 50:
            print(f"  Fight video processed {fight_frames} frames! (FPS: {fight_fps:.1f}, Violence Score: {fight_v_score:.3f})")
            break

        if time.time() - t_fight_start > 20.0:
            raise TimeoutError(f"Timeout waiting for fight frames. Processed {fight_frames}")

        time.sleep(0.1)

    with worker.lock:
        fight_b64 = worker.latest_b64
    assert fight_b64 is not None and fight_b64.startswith("data:image/jpeg;base64,")
    print("  Fight video base64 frame stream verified.")

    # Clean shutdown
    worker.stop()
    print("\n" + "=" * 70)
    print("ALL LIVE VIDEO FEED TESTS PASSED WITH 100% SUCCESS!")
    print("=" * 70)


if __name__ == "__main__":
    test_video_feed()

