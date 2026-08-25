# OBJECTIVE 4: Contextual Threat Validation using Pose-Gated Weapon Detection

## Limitation of Object-Only Weapon Detection
Standard object detection models (like YOLOv10) only identify the presence and location of objects such as firearms. However, simply detecting a gun in a frame does not always equate to an active threat. A gun could be lying unattended on a table or in a display case. Relying solely on object detection leads to a high rate of false positive alarms, where benign situations are flagged as active threats.

## Pose-Gated Contextual Filtering
To address this limitation, we introduce "Pose-Gated Contextual Filtering". This approach adds a secondary layer of intelligence by integrating human pose estimation (using a lightweight model like YOLOv8-pose). By simultaneously detecting weapons and human keypoints, we can determine the context of the weapon. Specifically, we look for physical interaction between a human (via their hands/wrists) and the detected weapon.

## Euclidean Wrist-to-Weapon Distance
When a person and a weapon are detected in the same frame, the system calculates the Euclidean distance between the center of the weapon's bounding box and the nearest visible human wrist (left or right). 
The calculation is:
`distance = sqrt((wrist_x - weapon_center_x)^2 + (wrist_y - weapon_center_y)^2)`

## Normalized Distance
Because cameras capture subjects at varying depths and scales, a raw pixel distance is unreliable. To create a scale-invariant metric, the Euclidean wrist-to-weapon distance is normalized against the physical size of the person in the frame. We use the diagonal of the person's bounding box for this normalization:

`normalized_distance = wrist_to_weapon_distance / person_bbox_diagonal`

This ensures that the threshold for identifying a "held" weapon remains consistent regardless of how close or far the person is from the camera.

## Threat States
Based on the `normalized_distance` and configurable thresholds (default `HAND_WEAPON_THRESHOLD = 0.35`), the system classifies each detected weapon into one of three contextual states:

1. **WEAPON HELD**: A gun is detected, a person is detected, and the person's wrist is sufficiently close to the weapon (`normalized_distance <= threshold`). This represents an active, high-priority threat.
2. **POSSIBLE THREAT**: A gun and person are detected, but the wrist distance is borderline (`threshold < normalized_distance <= threshold * 1.5`), or keypoint confidence is slightly lower. This state can warrant closer monitoring without immediately triggering a full alarm.
3. **WEAPON UNATTENDED**: A gun is detected, but there is no nearby human wrist or no person detected at all (`normalized_distance > threshold * 1.5`). This is generally treated as a non-active threat or requires a different operational response.

## Temporal Confirmation
To prevent false alarms caused by momentary glitches, motion blur, or bounding box jitter in a single frame, a temporal confirmation mechanism is implemented. The system requires the `WEAPON HELD` condition to persist across a predefined number of consecutive frames (default `CONFIRMATION_FRAMES = 5`) before escalating the status to a **"CONFIRMED THREAT"**.

## Limitations
1. **Occlusion**: If the weapon or the person's wrists are occluded (e.g., hidden behind a counter, in a pocket, or obstructed by the person's own body), the pose gating may fail to classify it as `WEAPON HELD`.
2. **Keypoint Inaccuracy**: Pose estimation models may occasionally misidentify joints (e.g., confusing an elbow for a wrist), which can skew the distance calculation.
3. **Complex Interactions**: The system relies on 2D distances. In a crowded scene where multiple people are overlapping, it might attribute the weapon to the wrong person's wrist.
4. **Computational Overhead**: Running both an object detector and a pose estimator concurrently increases GPU/CPU load, which requires careful optimization, particularly on edge devices (e.g., GTX 1650 4GB).
