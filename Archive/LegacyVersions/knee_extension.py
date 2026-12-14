
import cv2
import mediapipe as mp
import math
import time
import csv

from quality_score import calculate_quality_score
from collections import deque
from datetime import datetime
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ---------- SETTINGS ----------

MODEL_PATH = "pose_landmarker_lite.task"

SMOOTHING_WINDOW = 5
VISIBILITY_THRESHOLD = 0.5

# Experimental thresholds, not clinical limits
FLEXION_THRESHOLD = 115
EXTENSION_THRESHOLD = 165

MAX_TRACKING_GAP = 0.5

LEG_LANDMARKS = {
    "LEFT": (23, 25, 27),
    "RIGHT": (24, 26, 28)
}


# ---------- ANGLE CALCULATION ----------

def calculate_angle(a, b, c, width, height):
    ba = (
        (a.x - b.x) * width,
        (a.y - b.y) * height
    )
    bc = (
        (c.x - b.x) * width,
        (c.y - b.y) * height
    )

    dot = ba[0] * bc[0] + ba[1] * bc[1]

    mag_ba = math.hypot(*ba)
    mag_bc = math.hypot(*bc)

    if mag_ba < 1e-8 or mag_bc < 1e-8:
        return None

    cosine = dot / (mag_ba * mag_bc)
    cosine = max(-1.0, min(1.0, cosine))

    return math.degrees(math.acos(cosine))


# ---------- MEDIAPIPE ----------

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1
)

landmarker = vision.PoseLandmarker.create_from_options(
    options
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    landmarker.close()
    raise SystemExit("ERROR: Cannot open webcam.")


# ---------- SESSION STATE ----------

selected_leg = "LEFT"

angle_history = deque(maxlen=SMOOTHING_WINDOW)

repetitions = 0
stage = "WAITING_FOR_FLEXION"

rep_start = None
last_duration = None
last_valid_time = None

tracking_lost = False
tracking_gap_reported = False

event_counts = {}

# ---------- QUALITY SCORE TRACKING ----------

rep_max_angle = None
rep_total_frames = 0
rep_valid_frames = 0

last_quality_score = None
quality_results = []

def log_event(event, elapsed, leg, details=""):
    event_counts[event] = event_counts.get(event, 0) + 1

    print(
        f"[{elapsed:.2f}s] "
        f"{leg}: {event} {details}"
    )

def reset_quality_tracking():
    global rep_max_angle
    global rep_total_frames
    global rep_valid_frames

    rep_max_angle = None
    rep_total_frames = 0
    rep_valid_frames = 0


def reset_counter():
    global repetitions, stage
    global rep_start, last_duration, last_valid_time
    global tracking_lost, tracking_gap_reported
    reset_quality_tracking()

    repetitions = 0
    stage = "WAITING_FOR_FLEXION"

    rep_start = None
    last_duration = None
    last_valid_time = None

    tracking_lost = False
    tracking_gap_reported = False

    angle_history.clear()


# ---------- CSV ----------

filename = (
    "knee_diagnostic_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
    + ".csv"
)

csv_file = open(filename, "w", newline="")
writer = csv.writer(csv_file)

writer.writerow([
    "time_seconds",
    "selected_leg",
    "raw_angle",
    "smoothed_angle",
    "landmarks_visible",
    "stage",
    "repetitions",
    "rep_completed",
    "rep_duration_seconds",
    "tracking_gap_seconds",
    "events"
])

print("Diagnostic recording:", filename)

start_time = time.monotonic()
last_timestamp = -1


# ---------- MAIN LOOP ----------

try:
    while True:
        success, frame = cap.read()

        if not success:
            print("ERROR: Cannot read webcam frame.")
            break

        height, width = frame.shape[:2]

        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp = int(
            (time.monotonic() - start_time) * 1000
        )

        timestamp = max(
            timestamp,
            last_timestamp + 1
        )

        last_timestamp = timestamp

        result = landmarker.detect_for_video(
            mp_image, timestamp
        )

        elapsed = time.monotonic() - start_time

        raw_angle = None
        smoothed_angle = None
        landmarks_visible = False

        rep_completed = False
        completed_duration = None
        tracking_gap = None

        events = []

        # ---------- DETECTION ----------

        if result.pose_landmarks:
            landmarks = result.pose_landmarks[0]

            indices = LEG_LANDMARKS[selected_leg]

            hip, knee, ankle = [
                landmarks[i] for i in indices
            ]

            points = [hip, knee, ankle]

            landmarks_visible = all(
                p.visibility is not None
                and p.visibility > VISIBILITY_THRESHOLD
                and 0 <= p.x <= 1
                and 0 <= p.y <= 1
                for p in points
            )

            if landmarks_visible:
                raw_angle = calculate_angle(
                    hip, knee, ankle, width, height
                )

                if raw_angle is not None:
                    coords = [
                        (
                            int(p.x * width),
                            int(p.y * height)
                        )
                        for p in points
                    ]

                    # Draw on original frame
                    cv2.line(
                        frame, coords[0], coords[1],
                        (0, 255, 0), 3
                    )

                    cv2.line(
                        frame, coords[1], coords[2],
                        (0, 255, 0), 3
                    )

                    for point in coords:
                        cv2.circle(
                            frame, point, 7,
                            (0, 0, 255), -1
                        )

        # ---------- TRACKING DIAGNOSTICS ----------

        if raw_angle is None:

            angle_history.clear()

            if not tracking_lost:
                tracking_lost = True
                tracking_gap_reported = False

                events.append("TRACKING_LOST")

        else:

            if tracking_lost:
                events.append("TRACKING_RECOVERED")
                tracking_lost = False

            if last_valid_time is not None:
                tracking_gap = elapsed - last_valid_time

                
                if (
                    tracking_gap > MAX_TRACKING_GAP
                    and not tracking_gap_reported
                ):
                    events.append("TRACKING_GAP_EXCEEDED")

                    if stage in (
                        "EXTENDING",
                        "EXTENDED"
                    ):
                        events.append("REPETITION_ABORTED")
                        reset_quality_tracking()

                    stage = "WAITING_FOR_FLEXION"
                    rep_start = None
                    angle_history.clear()

                    tracking_gap_reported = True

            last_valid_time = elapsed

            angle_history.append(raw_angle)

            smoothed_angle = (
                sum(angle_history)
                / len(angle_history)
            )

        # Check prolonged tracking loss even before
        # detection recovers
        if (
            raw_angle is None
            and last_valid_time is not None
            and elapsed - last_valid_time
                > MAX_TRACKING_GAP
            and not tracking_gap_reported
        ):

            events.append("TRACKING_GAP_EXCEEDED")

            if stage in ("EXTENDING", "EXTENDED"):
                events.append("REPETITION_ABORTED")
		reset_quality_tracking()

            stage = "WAITING_FOR_FLEXION"
            rep_start = None

            tracking_gap_reported = True
	        # ---------- QUALITY DATA COLLECTION ----------

        if stage in ("EXTENDING", "EXTENDED"):
            rep_total_frames += 1

            if smoothed_angle is not None:
                rep_valid_frames += 1

                if (
                    rep_max_angle is None
                    or smoothed_angle > rep_max_angle
                ):
                    rep_max_angle = smoothed_angle

        # ---------- REPETITION STATE MACHINE ----------
	
        if smoothed_angle is not None:

            if stage == "WAITING_FOR_FLEXION":

                if smoothed_angle <= FLEXION_THRESHOLD:
                    stage = "FLEXED"
                    events.append("FLEXION_DETECTED")

 
            elif stage == "FLEXED":

                if smoothed_angle > FLEXION_THRESHOLD:
                    reset_quality_tracking()

                    rep_start = elapsed
                    stage = "EXTENDING"

                    rep_total_frames = 1
                    rep_valid_frames = 1
                    rep_max_angle = smoothed_angle

                    events.append("EXTENSION_STARTED")

            elif stage == "EXTENDING":

                if smoothed_angle >= EXTENSION_THRESHOLD:
                    stage = "EXTENDED"
                    events.append("EXTENSION_REACHED")

                elif smoothed_angle <= FLEXION_THRESHOLD:
                    stage = "FLEXED"
                    rep_start = None
                    events.append("EXTENSION_NOT_REACHED")
		    reset_quality_tracking()
		
            

            elif stage == "EXTENDED":

                if smoothed_angle <= FLEXION_THRESHOLD:

                    repetitions += 1
                    rep_completed = True

                    if rep_start is not None:
                        completed_duration = elapsed - rep_start
                        last_duration = completed_duration

                    if rep_total_frames > 0:
                        tracking_ratio = (
                            rep_valid_frames / rep_total_frames
                        )
                    else:
                        tracking_ratio = 0

                    last_quality_score = calculate_quality_score(
                        max_angle=rep_max_angle,
                        duration=completed_duration,
                        tracking_ratio=tracking_ratio
                    )

                    if last_quality_score is not None:
                        quality_results.append({
                            "repetition": repetitions,
                            "max_angle": round(rep_max_angle, 2),
                            "duration": round(completed_duration, 2),
                            "tracking_ratio": round(tracking_ratio, 3),
                            "score": last_quality_score["total_score"]
                        })

                        print(
                            f"REP {repetitions} | "
                            f"Quality Score: "
                            f"{last_quality_score['total_score']}/100"
                        )

                    stage = "FLEXED"
                    rep_start = None

                    reset_quality_tracking()

                    events.append("REPETITION_COMPLETED")



        # ---------- EVENT LOGGING ----------

        for event in events:
            log_event(
                event,
                elapsed,
                selected_leg,
                f"angle={smoothed_angle}"
            )

        # ---------- CSV ----------

        writer.writerow([
            round(elapsed, 3),
            selected_leg,
            (
                round(raw_angle, 2)
                if raw_angle is not None else ""
            ),
            (
                round(smoothed_angle, 2)
                if smoothed_angle is not None else ""
            ),
            landmarks_visible,
            stage,
            repetitions,
            rep_completed,
            (
                round(completed_duration, 3)
                if completed_duration is not None
                else ""
            ),
            (
                round(tracking_gap, 3)
                if tracking_gap is not None
                else ""
            ),
            ";".join(events)
        ])

        # ---------- DISPLAY ----------

        # Mirror preview only, not the landmark analysis
        frame = cv2.flip(frame, 1)

        raw_text = (
            f"Raw: {raw_angle:.1f} deg"
            if raw_angle is not None
            else "Raw: --"
        )

        smooth_text = (
            f"Smoothed: {smoothed_angle:.1f} deg"
            if smoothed_angle is not None
            else "Smoothed: --"
        )

        duration_text = (
            f"Last duration: {last_duration:.2f} s"
            if last_duration is not None
            else "Last duration: --"
        )

        lines = [
            f"Leg: {selected_leg}",
            raw_text,
            smooth_text,
            f"Stage: {stage}",
            f"Repetitions: {repetitions}",
            duration_text
        ]

        for i, line in enumerate(lines):
            cv2.putText(
                frame,
                line,
                (20, 35 + i * 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

        if raw_angle is None:
            cv2.putText(
                frame,
                "TRACKING LOST",
                (20, 270),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        cv2.putText(
            frame,
            "L: Left | R: Right | C: Reset | Q: Quit",
            (20, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Smart Rehabilitation - Diagnostics",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key in (ord("l"), ord("r"), ord("c")):

            new_leg = selected_leg

            if key == ord("l"):
                new_leg = "LEFT"

            elif key == ord("r"):
                new_leg = "RIGHT"

            if new_leg != selected_leg or key == ord("c"):

                selected_leg = new_leg
                reset_counter()

                log_event(
                    "COUNTER_RESET",
                    elapsed,
                    selected_leg
                )

finally:
    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()
    csv_file.close()

    print("\n--- SESSION SUMMARY ---")
    print("Final repetitions:", repetitions)

    for event, count in sorted(event_counts.items()):
        print(f"{event}: {count}")

    print("Diagnostic saved to:", filename)
