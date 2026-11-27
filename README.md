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