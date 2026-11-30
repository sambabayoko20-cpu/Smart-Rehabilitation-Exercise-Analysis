Smart Rehabilitation Exercise Analysis System

Project Overview
This graduation project develops a computer vision-based system for monitoring and evaluating rehabilitation exercises using a standard webcam.

Technologies
Python 3.12, OpenCV, MediaPipe Pose Landmarker, NumPy, SoundDevice and CSV data logging.

Current Implementation (V3)
- Real-time pose estimation
- Joint angle calculation
- Moving average smoothing (5 frames)
- Seated Knee Extension analysis
- Left and right leg selection
- Automatic repetition counting
- Incomplete extension detection
- Real-time exercise feedback
- Frame-based tracking quality assessment
- Improved interface visibility
- CSV diagnostic, quality score and session summary logging

Exercise Thresholds
- Knee flexion: ≤ 115°
- Knee extension: ≥ 165°
- Target repetition duration: 2–5 seconds

Quality Score
- Amplitude Score: 50 points
- Duration Score: 30 points
- Tracking Score: 20 points
- Total: 100 points
V3 calculates the tracking ratio using valid frames divided by total frames during each repetition.

Installation
pip install mediapipe opencv-python numpy sounddevice

Ensure that pose_landmarker_lite.task is available in the project directory.

Running the Application
python knee_extension_demo_v3.py

Controls
- L: Select left leg
- R: Select right leg
- C: Reset counter
- Q: End session

Experimental Results — November 27, 2026
Metric	Left Leg	Right Leg
Completed repetitions	5	5
Mean maximum angle	167.19°	174.47°
Mean duration	3.18 s	2.76 s
Tracking ratio (completed repetitions)	100%	100%
Mean quality score	100/100	100/100


The reference session also included one incomplete extension and three aborted attempts.

Limitations
- Tracking performance depends on camera position, lighting and landmark visibility.
- Angle smoothing introduces a small detection delay.
- Results are based on preliminary single-user testing.
- The quality score is not clinically validated.
- A score of 100 does not imply perfect pose estimation or medical accuracy.

Future Work
- Bodyweight Squat implementation
- Standing Arm Raise implementation
- Additional users and testing conditions
- Improved tracking robustness
- Further performance evaluation

Version History
V2: Knee extension analysis, repetition counting, quality scoring and session logging.

V3: Frame-based tracking ratio and improved interface readability.

Author
Lapegue Samba BAYOKO
Student ID: 210201907

:::writing{variant="document" id="58321"}
---

## Version 4.1 — Graded Scoring and Performance Optimization

**Release date:** November 30, 2026

### New Features

- Graded amplitude scoring.
- Graded duration scoring.
- Frame-based tracking quality assessment.
- Experimental camera setup metadata.
- Automatic peak-extension screenshots with final quality scores.
- Automatic screenshots of failed attempts.
- Asynchronous video recording.
- Real-time processing FPS display.
- Hip, knee and ankle landmark visibility indicators.
- Session timestamps and video recording diagnostics.

### Running Version 4.1

```bash
python knee_extension_demo_v41.py
```

The user can configure camera distance, camera height, camera side, lighting conditions, clothing, measurement method, initial exercise leg, automatic screenshots and video recording.

### Repetition Counting Rules

| Parameter | Value |
|---|---|
| Flexion threshold | 115° |
| Extension threshold | 165° |
| Smoothing window | 5 frames |
| Landmark visibility threshold | 0.5 |
| Maximum tracking gap | 0.5 seconds |

### Graded Quality Score — V4.0

The quality score is calculated using three components:

| Component | Maximum score |
|---|---:|
| Amplitude | 50 |
| Duration | 30 |
| Tracking | 20 |
| Total | 100 |

**Amplitude Score**

For completed repetitions, the amplitude score increases progressively from 30 points at 165° to 50 points at 175°. Angles above 175° do not receive additional points.

**Duration Score**

- 1 second or less: 0 points.
- Between 1 and 2.5 seconds: progressive increase.
- Between 2.5 and 4 seconds: 30 points.
- Between 4 and 6 seconds: progressive decrease.
- 6 seconds or more: 0 points.

**Tracking Score**

Tracking Score = 20 × (Valid Frames / Total Frames)

The scoring parameters are provisional experimental parameters and are not clinically validated.

### Experimental Results

Three preliminary experiments were conducted on November 30, 2026.

| Metric | Good | Shallow | Rushed |
|---|---:|---:|---:|
| Session ID | 201040 | 201751 | 202411 |
| Completed repetitions | 5 | 1 | 4 |
| Mean peak angle | 169.64° | 167.38° | 169.61° |
| Mean V3 simulated score | 100.00 | 100.00 | 97.50 |
| Mean V4 score | 89.27 | 84.76 | 82.67 |
| Incomplete extensions | 0 | 4 | 0 |
| Aborted attempts | 0 | 2 | 1 |
| Processing FPS | 5.70 | 5.37 | 5.71 |

V3 scores were recalculated using the measurements from completed V4.1 repetitions. They do not represent independent V3 recordings.

### Main Findings

- Graded scoring reduces score saturation.
- Repetitions with different measured amplitudes receive different scores.
- Faster repetitions receive lower duration scores.
- Asynchronous recording showed a preliminary performance improvement compared with V4.0.
- Processing delays can interrupt repetitions even when landmarks remain visible.

### Current Limitations

- The 10 FPS processing target has not yet been achieved.
- Landmark visibility does not guarantee anatomical accuracy.
- Frame-based smoothing may introduce delays during rapid movements.
- Incomplete and aborted repetitions do not receive quality scores.
- Camera position, lighting and occlusion may influence measurements.
- The shallow repetition experiment produced only one completed repetition.
- Video recording was unintentionally disabled during the Good experiment.
- Formal counting accuracy validation remains incomplete.
- The current scoring system is not a clinically validated rehabilitation assessment.

### Privacy

Personal video recordings and screenshots are stored locally and excluded from the public repository.

Only selected experimental CSV files and source code are included.

### Future Work

- Processing latency profiling.
- Console and CSV logging optimization.
- Evaluation of alternative smoothing methods.
- Formal manual repetition annotation.
- Validation of non-functional requirements.
- Development of squat and arm raise exercise modules.
- Exercise-specific quality scoring calibration.

---
:::