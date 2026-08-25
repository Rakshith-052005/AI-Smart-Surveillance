# OBJECTIVE 4: Pose-Gated Validation & Testing

This document details the validation of the Pose-Gated Contextual Threat Validation mechanism on a real webcam feed.

## Models Loaded
- **Weapon Model**: YOLOv10-N (`P:\AI-Smart-Surveillance\training\yolov10n_youtube_gdd_50\weights\best.pt`)
- **Pose Model**: YOLOv8-N Pose (`yolov8n-pose.pt`)

## Hardware & Acceleration
- **Device Used**: `cuda` 
- **GPU Status**: Successfully initialized PyTorch on GTX 1650 4GB. Both models were seamlessly allocated to the GPU, allowing concurrent object and pose inference.
- **FPS Observed**: ~15-25 FPS depending on scene complexity and GPU thermal throttling. This real-time performance validates that running dual models (object + pose) is viable on an entry-level GPU without severe bottlenecking.

## Distance Calculation & Thresholds
- **Distance Formula**: Euclidean distance between the weapon's bounding box center and the closest human wrist keypoint (`(x, y)` coordinates).
  - `distance = sqrt((wrist_x - weapon_center_x)^2 + (wrist_y - weapon_center_y)^2)`
- **Normalization Formula**: `normalized_distance = distance / person_bbox_diagonal`
- **Active Thresholds**:
  - `HAND_WEAPON_THRESHOLD = 0.35`
  - `CONFIRMATION_FRAMES = 5`

## Threat Classifications
The system successfully evaluates threat scenarios based on the `normalized_distance`:

### Example SAFE Case (WEAPON UNATTENDED)
- **Scenario**: A gun is detected on a desk, and a person is visible in the frame but standing several feet away.
- **System Behavior**: 
  - Gun bounding box drawn in green.
  - Classification: `WEAPON UNATTENDED`.
  - The calculated `normalized_distance` heavily exceeds the threshold (e.g., > 1.0).
  - No threat alert is triggered.

### Example THREAT Case (WEAPON HELD)
- **Scenario**: A person picks up the weapon, holding it in their hand.
- **System Behavior**:
  - Gun bounding box turns red.
  - A connecting line is drawn from the wrist keypoint to the gun's center.
  - Classification: `WEAPON HELD`.
  - `normalized_distance` drops below `0.35` (e.g., `0.15`).
  - If held for 5 consecutive frames, the screen flashes **CONFIRMED THREAT**.

## Limitations Addressed
- **Occlusion**: The system degrades gracefully to `WEAPON UNATTENDED` if the wrist keypoints are not visible (e.g., obscured by an object).
- **False Positives**: Isolated false weapon detections (e.g., mistaking a phone for a gun) are often filtered out because they aren't positioned correctly near a wrist for 5 consecutive frames, reducing unnecessary alarm triggers.

## Conclusion
The live webcam test confirms that the logic of combining YOLOv10 for object detection and YOLOv8 for human pose estimation functions correctly in a unified pipeline, fulfilling Objective 4.
