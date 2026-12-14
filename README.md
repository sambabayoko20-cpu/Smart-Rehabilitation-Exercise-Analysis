# Smart Rehabilitation Exercise Analysis System — V46

**Graduation project | Final academic prototype | December 2026**

## Project overview

A webcam-based computer vision system for monitoring seated knee extension exercises. It combines MediaPipe pose estimation, projected 2D knee angles, temporal repetition detection, experimental quality scoring and a desktop interface. The objective is to provide quantitative exercise feedback and document the trade-offs between tracking reliability, angle estimation and computational cost on modest hardware.

This is a research prototype, not a clinically validated medical device.

## Features and architecture

- Left/right leg selection, live pose and angle feedback, repetition counting and detection of incomplete or interrupted attempts.
- Tkinter interface with Session setup, Live exercise and History & results tabs.
- Calibrated V5 scoring with legacy V4 comparison.
- Adaptive tracking-gap handling and diagnostic landmark plausibility monitoring.
- Asynchronous CSV logging, optional video recording and repetition/failure screenshots.
- Session summaries, historical results and processing latency profiling.

```text
Webcam -> preprocessing -> MediaPipe Pose Landmarker
       -> landmark validation -> 2D knee angle
       -> temporal state machine -> repetition and quality assessment
       -> live GUI / asynchronous logging and recording / session history
```

| Module | Responsibility |
|---|---|
| `smart_rehab_v46.py` | Desktop GUI and session control |
| `knee_engine_v46.py` | Pose inference, tracking, state machine and session processing |
| `async_csv_logger.py` | Background CSV writing |
| `video_recording_v45h.py` | Recording infrastructure |
| `quality_score_v5_calibrated.py` | Calibrated experimental scoring |
| `quality_score_v4.py` | Historical scoring reference |

The V46 engine is derived from V4.5-H; historical output filenames may retain the V45H identifier.

## Installation

Tested development environment: Windows, Python 3.12.10, Intel Celeron N3060, approximately 8 GB RAM, integrated Intel graphics. MediaPipe 1.2.0, OpenCV 5.0.0.93 and NumPy 2.4.3 were used locally.

```bash
python -m pip install -r requirements.txt
```

Tkinter is included in standard Windows Python installations. The requirements file also includes research dependencies. The local environment passed `python -m pip check`; installation in a clean environment has not yet been verified. Avoid installing multiple OpenCV distributions together.

Download the Full Pose Landmarker model from the [official MediaPipe documentation](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) and place it in the project root as `pose_landmarker_full.task`. The Full and Heavy models are excluded from version control. The Lite model is retained for historical experiments; the final GUI uses Full.

## Running the application

```bash
python smart_rehab_v46.py
```

1. Configure the exercise leg and recording preferences in Session setup.
2. Start the session and position the camera so the hip, knee and ankle remain visible.
3. Use **Arm session [S]** while seated in the flexed position.
4. Wait for the warmup to finish and the MEASURING phase to begin.
5. Perform the exercise; use **Stop & save [Q]** to end early if needed.
6. Review the saved results in History & results; use Refresh history to reload summaries.

### Reference configuration

| Parameter | Value |
|---|---|
| Pose model | Full |
| Observed camera resolution | 640 x 480 |
| Inference resolution | 320 x 240 |
| Angle representation | Projected 2D |
| Smoothing window | 1 observation |
| Flexion / extension start / extension thresholds | 115 / 125 / 165 degrees |
| Landmark visibility threshold | 0.5 |
| Warmup / measurement | 10 / 60 seconds |

These are experimental settings, not prescribed rehabilitation targets.

## Repetition detection

The angle is calculated from hip, knee and ankle landmarks. The main states are WAITING_FOR_FLEXION, FLEXED, EXTENDING and EXTENDED. A completed repetition requires flexion, extension and return to flexion. Temporal confirmation and adaptive tracking-gap management reduce some false transitions, but may also miss genuine movements. Plausibility monitoring remains diagnostic rather than a hard rejection filter.

## Quality assessment

V5.0-calibrated reports GES (overall exercise score), MQS (movement quality score) and a legacy V4 score for comparison. Amplitude, duration and tracking information contribute to the assessment; MQS separates movement quality from tracking reliability. Only completed repetitions are scored. Session tracking validity and completion rate are reported separately.

The calibrated configuration uses an angle lower reference of 150 degrees and target of 175 degrees, duration lower reference of 0.5 s, ideal interval of 2.25–4 s and upper reference of 7 s. These are heuristic calibration parameters, not clinical norms. See the scoring module for implementation details. A high score does not establish correct posture or anatomical accuracy.

## Final experimental evaluation

### Offline model and resolution comparison (V45I)

Three recorded sessions with ten reported physical repetitions each were replayed with two models and three inference resolutions (18 configurations, 6,600 inferences over 1,100 source observations).

| Model | Resolution | A | B | C | Total detected / reference |
|---|---|---:|---:|---:|---:|
| Lite | 320 x 240 | 2 | 0 | 0 | 2/30 |
| Lite | 480 x 360 | 1 | 0 | 0 | 1/30 |
| Lite | 640 x 480 | 2 | 0 | 0 | 2/30 |
| Full | 320 x 240 | 10 | 10 | 9 | 29/30 |
| Full | 480 x 360 | 9 | 10 | 8 | 27/30 |
| Full | 640 x 480 | 9 | 10 | 8 | 27/30 |

Full at 320 x 240 was selected for its observed counting performance, not because it was the fastest configuration. The 29/30 ratio (96.67%) is a count comparison, not independently matched repetition recall.

### Manual 2D angle agreement (V45J)

Sixty images (20 from each of the three recordings) were manually annotated at the hip, knee and ankle and compared with Full 320 x 240 estimates.

| Metric | Result |
|---|---:|
| Mean absolute error | 6.74 degrees |
| Root mean squared error | 8.88 degrees |
| Mean signed error (model minus manual) | -3.70 degrees |
| Maximum absolute error | 26.42 degrees |

The reference is a single-annotator projected 2D angle, not independent anatomical 3D ground truth. The observations are clustered within three recordings; no clinical generalization is justified.

### Live robustness and GUI evaluation

| Session | Reported physical repetitions | Completed by system | Incomplete attempts | Tracking validity | Processing FPS |
|---|---:|---:|---:|---:|---:|
| Full reference | 10 | 10 | 0 | 100% | 4.187 |
| Robustness first trial | 10 | 0 | 11 | 100% | 3.949 |
| Robustness repeat | 10 | 10 | 0 | 100% | 4.015 |
| Tracking interruption | 10 | 8 | 2 | 73.65% | 4.601 |
| Mixed complete/shallow | 5 complete + 5 shallow | 5 | 5 | 100% | 3.919 |
| V46 GUI initial trial | 10 | 10 | 0 | 100% | 3.887 |
| V46 GUI tracking-loss trial | 11 | 10 | 2 | 79.85% | 4.372 |

Counts are based on participant reports and available recordings, not independently matched clinical labels. Incomplete attempts are system events and may include false detections. The first robustness trial is retained to document failure rather than selectively reporting successful sessions. The latest GUI trial had 10 scored repetitions, mean GES 94.93 and MQS 90.79; CSV accepted/written counts matched. Tracking validity is not angle accuracy.

The V45K asynchronous processing experiment produced 7 completed repetitions out of 10 reported and 3.694 FPS, versus 10/10 and 4.187 FPS in the Full reference session. Because these were different live sessions, this is not a controlled causal comparison. The V45H-derived engine was retained. The 10 FPS target remains unmet.

## Historical experimental evidence

The following sections summarize earlier development stages and are not claims about the final GUI.

## Performance Profiling

V4.2 introduced detailed processing latency measurements.

The profiler measures:

- Webcam acquisition.
- Image preprocessing.
- MediaPipe inference.
- Angle calculation and landmark drawing.
- Smoothing and tracking gap management.
- State machine processing.
- Diagnostic logging.
- Interface rendering.
- Video queue submission.
- Display waiting time.
- Total processing latency.

Mean, 95th percentile and maximum latency are reported.

MediaPipe inference remains the primary processing bottleneck.

## Pose Model Evaluation

Lite, Full and Heavy models were compared using the same recorded input and manually annotated 2D reference angles.

### Model Comparison at 640 x 480

| Model | Angle MAE | Mean inference latency | Repetitions detected |
|---|---:|---:|---:|
| Lite | 20.60 degrees | 144.19 ms | 0/10 |
| Full | 8.03 degrees | 240.19 ms | 8/10 |
| Heavy | 3.44 degrees | 1124.76 ms | 10/10 |

The Heavy model achieved the lowest angle error but introduced substantial processing latency.

The Full model was selected as the experimental compromise at that stage between angle estimation and computational cost.

### Full Model Resolution Comparison

| Resolution | 2D angle MAE | Repetitions detected |
|---|---:|---:|
| 640 x 480 | 8.03 degrees | 8/10 |
| 320 x 240 | 7.54 degrees | 9/10 |

The 480 x 360 configuration produced no valid angle observations in the corresponding Full model benchmark.

This was specific to that earlier benchmark; later replay tests produced valid observations at this resolution.

The 320 x 240 configuration was selected for further experimentation based on its observed angle error and repetition counting results.

The manual reference represents projected 2D angles rather than independent anatomical 3D measurements.

## Tracking Robustness

### V4.4 - Adaptive Tracking Gap

The system distinguishes tracking loss from processing delays.

The tracking gap limit adapts to recent observation intervals.

Relevant events include:

- TRACKING_LOST
- TRACKING_RECOVERED
- TRACKING_GAP_EXCEEDED
- PROCESSING_DELAY
- REPETITION_ABORTED

### V4.5-A - Pose Diagnostics

Pose diagnostics are recorded during SETUP, WARMUP and MEASURING.

The system distinguishes:

- Missing pose detections.
- Low landmark visibility.
- Out-of-bounds landmarks.
- Unavailable joint angles.
- Valid tracking observations.

### V4.5-B - Temporal Confirmation

State transitions require consecutive qualifying observations.

Historical replay experiments preserved 30 completed repetitions across three normal exercise sessions.

However, physical testing identified missed repetitions caused by restrictive confirmation conditions.

### V4.5-C - Plausibility Monitoring

The system monitors:

- Angular velocity.
- Apparent thigh length changes.
- Apparent shin length changes.
- Hip displacement.
- Knee displacement.
- Ankle displacement.
- Recovery stabilization.

Plausibility warnings are diagnostic only.

They do not currently reject observations or modify quality scores.

## Asynchronous CSV Logging

V4.5-D introduces a dedicated background CSV writer.

The architecture uses:

- A bounded queue.
- Buffered batch writing.
- Periodic flushing.
- Queue draining during session shutdown.
- Accepted and written row counters.
- Explicit logging error reporting.

The logger was evaluated through synthetic stress tests, realistic-rate benchmarks, historical replay and physical integration tests.

No row-count mismatches were reported in the completed physical integration sessions.

Successful closing and matching row counts do not guarantee protection against power failure or operating system storage failures.

## Physical Integration Results

Four physical integration sessions were conducted on December 7, 2026.

| Test | Physical repetitions | Detected repetitions | Incomplete | Aborted | FPS |
|---|---:|---:|---:|---:|---:|
| C1 | 10 | 7 | 3 | 0 | 4.063 |
| C2 | 10 | 10 | 0 | 0 | 4.131 |
| C3 | 10 | 10 | 0 | 0 | 4.022 |
| C4 | 6 | 5 | 0 | 1 | 4.441 |
| Total | 36 | 32 | 3 | 1 | - |

### Summary

- Completed repetition count: 32/36.
- Observed counting ratio: 88.89%.
- Valid angle observations: 935/1001.
- Valid observation ratio: 93.41%.
- Mean session processing FPS: 4.164.
- Asynchronous CSV rows: 3118.
- CSV integrity checks: 4/4 successful.

C4 included deliberate tracking interruption and recovery.

The system correctly aborted an interrupted attempt but missed the first complete repetition after recovery.

Physical repetition references are based on participant counts and available video review.

These results are preliminary single-user development results, not independent clinical validation.


## Previous Experimental Results

### V3 - November 27, 2026

| Metric | Left leg | Right leg |
|---|---:|---:|
| Completed repetitions | 5 | 5 |
| Mean peak angle | 167.19 degrees | 174.47 degrees |
| Mean duration | 3.18 s | 2.76 s |
| Tracking ratio | 100% | 100% |
| Mean quality score | 100 | 100 |

The reference session also included one incomplete extension and three aborted attempts.

### V4.1 - November 30, 2026

| Metric | Good | Shallow | Rushed |
|---|---:|---:|---:|
| Completed repetitions | 5 | 1 | 4 |
| Incomplete extensions | 0 | 4 | 0 |
| Aborted attempts | 0 | 2 | 1 |
| Mean peak angle | 169.64 | 167.38 | 169.61 |
| Mean V4 score | 89.27 | 84.76 | 82.67 |
| Processing FPS | 5.70 | 5.37 | 5.71 |

These preliminary experiments motivated further performance profiling, angle validation and tracking robustness improvements.


## Automated tests and reproducibility

```bash
python -m unittest -v test_async_csv_logger test_async_csv_logger_extended
python test_quality_score_v5_calibrated.py
```

Historical tests and benchmarks cover logging, shutdown, transition confirmation, model comparison, scoring and recovery. Some require private recordings, annotations and CSV datasets. Archived modules may need to be restored to their original paths for historical scripts. Full external reproducibility and a final post-archive test run remain to be verified.

## Project organization

The six application modules, requirements and README are maintained at the project root. Historical Python prototypes are stored locally under `Archive/LegacyVersions/`. Research scripts and experimental folders retain their original locations where possible to preserve relative paths. Private recordings and session outputs are not required to launch the GUI.

## Limitations and future work

- Low processing frequency can miss brief extensions; MediaPipe inference remains the primary bottleneck.
- Occlusion, camera positioning, lighting and landmark confusion can affect angles and repetition counts.
- High landmark visibility does not guarantee correct anatomical localization.
- Trunk compensation and other exercises are not currently evaluated.
- Scoring thresholds require independent exercise-specific and clinical validation.
- Current evidence is limited to small, predominantly single-participant development experiments.
- Future work includes higher-throughput inference, more robust tracking, independent multi-participant validation, postural compensation analysis and additional exercises such as squats and standing arm raises.

## Privacy and medical disclaimer

Personal images, recordings and experimental CSV data are excluded from new commits by default. Previously tracked files have been staged for removal from the current branch; historical commits may still contain them. Private datasets are not distributed with the application.

This software is for academic research and demonstration. It does not diagnose conditions, prescribe exercises or replace a qualified rehabilitation professional.

## Author

Lapegue Samba BAYOKO
