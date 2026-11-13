import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard.pipeline_worker import SurveillancePipeline
import cv2

p = SurveillancePipeline()
print("Pipeline initialized. Model statuses:")
for k, v in p.model_status.items():
    print(f"  {k}: {v['name']} -> {v['status']}")

frame = cv2.imread('alerts/snapshots/genuine_violence_detected_20261109_115322_234.jpg')
if frame is not None:
    rgb, tel = p.process_frame(frame, 'Test-Camera')
    print("Process frame success!")
    print("Frame shape:", rgb.shape)
    print("Telemetry:", tel)
else:
    print("Test snapshot not found!")
