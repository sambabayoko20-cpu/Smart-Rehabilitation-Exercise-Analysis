Smart Rehabilitation Exercise Analysis System

Project Overview
This graduation project aims to develop a computer vision-based system for analyzing rehabilitation exercises in real time using a standard webcam.

Technologies
- Python 3.12
- OpenCV
- MediaPipe Pose Landmarker
- CSV data logging
Current Features
- Real-time human pose detection
- Joint angle calculation
- Seated knee extension analysis
- Automatic repetition counting
- Exercise quality scoring
- Session summaries and diagnostic data export
- Left and right leg selection

Quality Scoring System
The experimental score is calculated out of 100 points:

Installation
pip install mediapipe opencv-python sounddevice

Running the Application
python knee_extension_demo_v2.py

Experimental Results
Detected repetitions
5/5

Average quality score
94.07/100
Sample diagnostic, quality score and session summary CSV files are included.

Current Limitations
- Camera positioning and lighting affect tracking performance.
- Joint angles are estimated using 2D projections.
- Tracking scores may be affected by processing frame rate.
- The scoring system has not been clinically validated.

Future Development
- Standing arm raise analysis
- Bodyweight squat analysis
- Improved tracking and scoring reliability
- Extended testing and validation

Author
Lapegue Samba BAYOKO
Graduation Project – 2026