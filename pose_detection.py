
import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Configure the MediaPipe pose model
options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path="pose_landmarker_lite.task"
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1
)

landmarker = vision.PoseLandmarker.create_from_options(options)

# Open the webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Webcam not available.")
    landmarker.close()
    raise SystemExit

# Body joint connections
connections = [
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28)
]

print("Pose detection started!")
print("Press Q to exit.")

start_time = time.monotonic()
last_timestamp = -1

while True:
    success, frame = camera.read()

    if not success:
        print("ERROR: Cannot read webcam.")
        break

    # Mirror the webcam image
    frame = cv2.flip(frame, 1)

    # Convert the image to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    # Generate increasing timestamps
    timestamp = int((time.monotonic() - start_time) * 1000)
    timestamp = max(timestamp, last_timestamp + 1)
    last_timestamp = timestamp

    # Detect body landmarks
    result = landmarker.detect_for_video(mp_image, timestamp)

    if result.pose_landmarks:
        landmarks = result.pose_landmarks[0]
        height, width = frame.shape[:2]

        # Draw the skeleton
        for start, end in connections:
            p1 = landmarks[start]
            p2 = landmarks[end]

            if p1.visibility > 0.5 and p2.visibility > 0.5:
                point1 = (int(p1.x * width), int(p1.y * height))
                point2 = (int(p2.x * width), int(p2.y * height))

                cv2.line(frame, point1, point2, (0, 255, 0), 2)

        # Draw detected joints
        for landmark in landmarks:
            if landmark.visibility > 0.5:
                x = int(landmark.x * width)
                y = int(landmark.y * height)

                cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

        cv2.putText(
            frame, "POSE DETECTED",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )

    else:
        cv2.putText(
            frame, "NO POSE DETECTED",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 0, 255), 2
        )

    cv2.imshow("Graduation Project - Pose Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
landmarker.close()
cv2.destroyAllWindows()
