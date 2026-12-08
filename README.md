
# Smart Rehabilitation Exercise Analysis System

## 1. Project Overview

This graduation project develops a computer vision-based system for monitoring and evaluating rehabilitation exercises using a standard webcam.

The system uses human pose estimation, joint angle calculation, temporal state machines and quantitative exercise assessment.

The current implemented exercise is Seated Knee Extension.

**Current prototype: V4.5-D**

**Development status: V4.5-E preliminary investigation**

Last updated: December 8, 2026.

## 2. Technologies

Tested development environment:

| Technology | Version |
|---|---|
| Python | 3.12.10 |
| MediaPipe | 1.2.0 |
| OpenCV | 5.0.0.93 |
| NumPy | 2.4.3 |
| Matplotlib | 3.11.2 |
| Operating system | Windows |

Additional technologies include SoundDevice, CSV logging, multithreading and asynchronous queues.

## 3. System Architecture

The processing pipeline consists of:

1. Webcam frame acquisition.
2. Image preprocessing.
3. MediaPipe pose estimation.
4. Landmark visibility and coordinate validation.
5. Joint angle calculation.
6. Optional angle smoothing.
7. Landmark plausibility monitoring.
8. Temporal state machine.
9. Repetition counting and quality assessment.
10. Real-time visual feedback.
11. Asynchronous data and media recording.
12. Session summary and performance profiling.

## 4. Current Features

- Real-time human pose estimation.
- Seated Knee Extension analysis.
- Left and right leg selection.
- Automatic repetition counting.
- Incomplete and aborted attempt detection.
- Graded exercise quality scoring.
- Selectable pose estimation models.
- Selectable inference resolutions.
- Configurable smoothing windows.
- Adaptive tracking gap management.
- Temporal transition confirmation.
- All-phase pose diagnostics.
- Landmark plausibility monitoring.
- Asynchronous CSV logging.
- Asynchronous video recording.
- Automatic repetition and failure screenshots.
- Processing latency profiling.
- Experimental camera setup metadata.
- Automatic session summaries.

## 5. Installation

Python 3.12 is recommended.

Install the required packages:

```bash
python -m pip install mediapipe numpy matplotlib sounddevice
```

MediaPipe installs OpenCV Contrib as a dependency in the tested environment.

Avoid installing multiple OpenCV distributions in a new environment unless required.

The development environment has been tested locally. Clean-environment installation reproducibility remains to be verified.

### MediaPipe Models

The system supports:

- pose_landmarker_lite.task
- pose_landmarker_full.task
- pose_landmarker_heavy.task

Download the required models from the official MediaPipe Pose Landmarker documentation:

https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker

Place the model files in the project root directory.

The Full and Heavy models are excluded from version control.

## 6. Running the Application

Run the current experimental prototype:

```bash
python knee_extension_profile_v45d.py
```

The program provides configuration options for the pose model, inference resolution, smoothing window, exercise leg, camera setup and recording preferences.

### Current Experimental Configuration

| Parameter | Value |
|---|---|
| Pose model | Full |
| Camera resolution | 640 x 480 |
| Inference resolution | 320 x 240 |
| Angle representation | 2D |
| Smoothing window | 1 observation |
| Flexion threshold | 115 degrees |
| Extension start threshold | 125 degrees |
| Extension threshold | 165 degrees |
| Landmark visibility threshold | 0.5 |
| Transition confirmation | 2 consecutive valid observations |
| Warmup duration | 10 seconds |
| Measurement duration | 60 seconds |

This configuration is an experimental candidate and has not been definitively validated.

### Controls

- S: Arm the measurement session.
- L: Select the left leg.
- R: Select the right leg.
- C: Reset the repetition counter.
- Q: End the session.

### Session Phases

- SETUP: Camera positioning and tracking preparation.
- WARMUP: Initial stabilization.
- MEASURING: Exercise counting and evaluation.
- FINISHED: Measurement completed.

Exercise repetitions should begin only when the MEASURING phase starts.

## 7. Repetition Detection

The knee angle is calculated using the hip, knee and ankle landmarks.

The state machine includes:

- WAITING_FOR_FLEXION
- FLEXED
- EXTENDING
- EXTENDED

A completed repetition requires an initial flexion, a confirmed extension and a confirmed return to flexion.

Incomplete extensions, tracking interruptions and unfinished attempts are recorded separately.

V4.5-B introduced temporal confirmation to reduce false transitions caused by unstable pose estimation.

## 8. Quality Score

The current scoring algorithm is V4.0.

| Component | Maximum score |
|---|---:|
| Amplitude | 50 |
| Duration | 30 |
| Tracking | 20 |
| Total | 100 |

### Amplitude Score

For completed repetitions:

- 165 degrees: 30 points.
- Between 165 and 175 degrees: progressive increase.
- 175 degrees or above: 50 points.

### Duration Score

- 1 second or less: 0 points.
- Between 1 and 2.5 seconds: progressive increase.
- Between 2.5 and 4 seconds: 30 points.
- Between 4 and 6 seconds: progressive decrease.
- 6 seconds or more: 0 points.

### Tracking Score

Tracking Score = 20 x (Valid Frames / Total Frames)

Only completed repetitions receive quality scores.

The scoring parameters are provisional and are not clinically validated.

A score of 100 does not guarantee anatomical accuracy, correct posture or reliable tracking throughout the entire session.

## 9. Performance Profiling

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

## 10. Pose Model Evaluation

Lite, Full and Heavy models were compared using the same recorded input and manually annotated 2D reference angles.

### Model Comparison at 640 x 480

| Model | Angle MAE | Mean inference latency | Repetitions detected |
|---|---:|---:|---:|
| Lite | 20.60 degrees | 144.19 ms | 0/10 |
| Full | 8.03 degrees | 240.19 ms | 8/10 |
| Heavy | 3.44 degrees | 1124.76 ms | 10/10 |

The Heavy model achieved the lowest angle error but introduced substantial processing latency.

The Full model was selected as the current experimental compromise between angle estimation and computational cost.

### Full Model Resolution Comparison

| Resolution | 2D angle MAE | Repetitions detected |
|---|---:|---:|
| 640 x 480 | 8.03 degrees | 8/10 |
| 320 x 240 | 7.54 degrees | 9/10 |

The 480 x 360 configuration produced no valid angle observations in the corresponding Full model benchmark.

The cause remains under investigation.

The 320 x 240 configuration was selected for further experimentation based on its observed angle error and repetition counting results.

The manual reference represents projected 2D angles rather than independent anatomical 3D measurements.

## 11. Tracking Robustness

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

## 12. Asynchronous CSV Logging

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

## 13. Physical Integration Results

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

## 14. Current Investigation - V4.5-E

Four missed repetitions were identified:

| Failure | Identified algorithmic condition |
|---|---|
| F01 | Measured extension threshold not reached |
| F02 | Insufficient consecutive extension observations |
| F03 | Non-consecutive extension confirmations |
| F04 | Flexion confirmation delayed after tracking recovery |

Preliminary offline investigations compare:

- Two consecutive observations.
- Single-observation confirmation.
- Two qualifying observations among three.

Additional strategies involving hysteresis and adaptive confirmation remain under investigation.

No V4.5-E correction has been integrated into the main application.

## 15. Automated Tests

Run the logger tests:

```bash
python -m unittest -v test_async_csv_logger
python -m unittest -v test_async_csv_logger_extended
```

Run the integration-related tests:

```bash
python -m unittest -v test_session_shutdown_v45d
python -m unittest -v test_integration_errors_v45d
```

The tests cover asynchronous writing, queue saturation, row integrity, shutdown behavior and simulated logging failures.

### Benchmark Scripts

- benchmark_inference_resolution.py
- benchmark_pose_models.py
- benchmark_full_resolution.py
- benchmark_state_machine_v45b.py
- benchmark_landmark_plausibility.py
- benchmark_plausibility_v45c.py
- benchmark_async_csv_logger.py
- benchmark_logging_realistic.py
- benchmark_integration_v45d.py

Some benchmarks require local experimental recordings, annotations or CSV files that are not included in the public repository.

Full external benchmark reproducibility remains incomplete.

## 16. Previous Experimental Results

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

## 17. Current Limitations

- The 10 FPS processing target has not been achieved.
- Landmark visibility does not guarantee anatomical accuracy.
- Camera position, lighting and occlusion affect pose estimation.
- Low observation frequency can cause missed transitions.
- Temporal confirmation may reject genuine repetitions.
- Recovery after tracking loss can delay repetition detection.
- Trunk compensation is not currently evaluated.
- Quality scoring requires exercise-specific calibration.
- Session reliability must be distinguished from repetition quality.
- Current experiments involve a single participant.
- Independent validation remains incomplete.
- The system is not a clinically validated medical device.

## 18. Privacy

Personal recordings, screenshots and local experimental datasets are excluded from new commits by default.

Selected historical experimental CSV files may remain in the repository.

The .gitignore file does not remove files that were previously tracked.

The repository is intended primarily to document source code, experimental methodology and technical results.

## 19. Version History

| Version | Main contribution |
|---|---|
| V1 | Webcam and pose estimation prototype |
| V2 | Knee extension and repetition counting |
| V3 | Frame-based tracking score |
| V4.1 | Graded scoring and asynchronous recording |
| V4.2 | Detailed performance profiling |
| V4.3 | Inference configuration and optimization |
| V4.4 | Adaptive tracking gap management |
| V4.5-A | All-phase pose diagnostics |
| V4.5-B | Temporal transition confirmation |
| V4.5-C | Landmark plausibility monitoring |
| V4.5-D | Asynchronous CSV logging |
| V4.5-E | Tracking robustness investigation - ongoing |
| V4.6 | Quality score calibration - planned |

## 20. Future Work

- Complete the transition confirmation benchmark.
- Improve recovery after tracking interruption.
- Evaluate angle stabilization methods.
- Investigate postural compensation.
- Perform offline regression testing.
- Conduct new physical validation sessions.
- Calibrate and freeze the knee extension quality score.
- Perform independent validation.
- Improve processing performance.
- Implement Bodyweight Squat analysis.
- Implement Standing Arm Raise analysis.
- Evaluate additional participants and camera conditions.

## Author

Lapegue Samba BAYOKO

Student ID - 210201907
