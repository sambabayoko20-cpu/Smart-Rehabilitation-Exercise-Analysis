
import cv2
import mediapipe as mp
import math
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


def calculate_angle(a, b, c):
    """Calculate the angle ABC in degrees."""
    ba = (a.x - b.x, a.y - b.y)
    bc = (c.x - b.x, c.y - b.y)

    dot = ba[0] * bc[0] + ba[1] * bc[1]

    norm_ba = math.hypot(*ba)
    norm_bc = math.hypot(*bc)

    if norm_ba == 0 or norm_bc == 0:
        return None

    cosine = dot / (norm_ba * norm_bc)
    cosine = max(-1.0, min(1.0, cosine))

    return math.degrees(math.acos(cosine))


options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path="pose_landmarker_lite.task"
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1
)

landmarker = vision.PoseLandmarker.create_from_options(options)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Webcam unavailable.")
    landmarker.close()
    raise SystemExit

connections = [
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28)
]

start_time = time.monotonic()
last_timestamp = -1

print("Joint angle analysis started.")
print("Press Q to quit.")

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("ERROR: Cannot read frame.")
            break

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(
            (time.monotonic() - start_time) * 1000
        )
        timestamp = max(timestamp, last_timestamp + 1)
        last_timestamp = timestamp

        result = landmarker.detect_for_video(
            mp_image, timestamp
        )

        if result.pose_landmarks:
            landmarks = result.pose_landmarks[0]

            for start, end in connections:
                p1 = landmarks[start]
                p2 = landmarks[end]

                if (
                    p1.visibility > 0.5
                    and p2.visibility > 0.5
                ):
                    point1 = (
                        int(p1.x * width),
                        int(p1.y * height)
                    )
                    point2 = (
                        int(p2.x * width),
                        int(p2.y * height)
                    )

                    cv2.line(
                        frame, point1, point2,
                        (0, 255, 0), 2
                    )

            for point in landmarks:
                if point.visibility > 0.5:
                    x = int(point.x * width)
                    y = int(point.y * height)

                    cv2.circle(
                        frame, (x, y), 4,
                        (0, 0, 255), -1
                    )

            # Left shoulder, elbow and wrist
            shoulder = landmarks[11]
            elbow = landmarks[13]
            wrist = landmarks[15]

            if all(
                p.visibility > 0.5
                for p in (shoulder, elbow, wrist)
            ):
                angle = calculate_angle(
                    shoulder, elbow, wrist
                )

                if angle is not None:
                    cv2.putText(
                        frame,
                        f"Elbow angle: {angle:.1f} deg",
                        (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"{angle:.0f}",
                        (
                            int(elbow.x * width) + 15,
                            int(elbow.y * height) - 15
                        ),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2
                    )
            else:
                cv2.putText(
                    frame,
                    "Elbow landmarks not fully visible",
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 165, 255),
                    2
                )
        else:
            cv2.putText(
                frame,
                "NO POSE DETECTED",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        cv2.imshow(
            "Graduation Project - Joint Angle",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    landmarker.close()
    cv2.destroyAllWindows()
