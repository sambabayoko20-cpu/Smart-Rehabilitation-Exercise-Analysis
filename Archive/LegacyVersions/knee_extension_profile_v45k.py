"""Smart Rehabilitation Exercise Analysis - seated knee extension prototype.

Experimental thresholds and quality score; not a clinical assessment.
Requires quality_score_v4.py, quality_score_v5_calibrated.py and pose_landmarker_lite.task in the same folder.
"""
import csv
import statistics
import math
import time
import queue
import threading
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from async_csv_logger import AsyncCSVLogger
from video_recording_v45h import RecordingGroup
from quality_score_v4 import calculate_quality_score as legacy_score, SCORE_VERSION as LEGACY_VERSION
from quality_score_v5_calibrated import calculate_quality_score, SCORE_VERSION, DEFAULT_CONFIG

MODEL_PATH = "pose_landmarker_lite.task"
SMOOTHING_WINDOW = 1
VISIBILITY_THRESHOLD = 0.5
FLEXION_THRESHOLD = 115
EXTENSION_THRESHOLD = 165
EXTENSION_START_THRESHOLD = 125
CONFIRMATION_FRAMES = 2
MAX_TRACKING_GAP = 0.5
LEG_LANDMARKS = {"LEFT": (23, 25, 27), "RIGHT": (24, 26, 28)}


class PlausibilityMonitor:
    """Diagnostic only: never changes the angle or repetition state."""
    fields = ("angular_speed", "thigh_change_pct", "shin_change_pct",
              "hip_speed", "knee_speed", "ankle_speed")
    limits = (250, 50, 50, 300, 500, 800)
    warnings = ("HIGH_ANGULAR_VELOCITY", "THIGH_LENGTH_INSTABILITY",
                "SHIN_LENGTH_INSTABILITY", "HIP_DISPLACEMENT",
                "KNEE_DISPLACEMENT", "ANKLE_DISPLACEMENT")

    def __init__(self):
        self.previous = None
        self.context = None
        self.streak = 0

    def update(self, t, context, angle, coords, width, height):
        values = [None] * 6
        flags = []
        if context != self.context:
            self.previous = None
            self.streak = 0
            self.context = context
        if angle is None or not math.isfinite(angle):
            self.previous = None
            self.streak = 0
            return "TRACKING_INVALID", "", 0, None, *values
        pts = [(coords[i]*width, coords[i+1]*height) for i in (0,3,6)]
        if not all(math.isfinite(v) for pt in pts for v in pt):
            self.previous = None
            self.streak = 0
            return "TRACKING_INVALID", "NONFINITE_COORDINATES", 0, None, *values
        dt = t-self.previous[0] if self.previous else None
        if dt is None or not 0 < dt <= 0.5:
            self.streak = 1
            flags.append("INSUFFICIENT_HISTORY")
        else:
            _, old_angle, old = self.previous
            values[0] = abs(angle-old_angle)/dt
            for i in (0,1):
                length = math.dist(old[i],old[i+1])
                values[i+1] = 100*abs(math.dist(pts[i],pts[i+1])-length)/length if length > 0 else None
            for i in range(3):
                values[i+3] = math.dist(pts[i],old[i])/dt
            flags.extend(w for v,limit,w in zip(values,self.limits,self.warnings) if v is not None and v > limit)
            self.streak = 1 if flags else self.streak+1
        self.previous = (t,angle,pts)
        if self.streak < 3:
            flags.append("RECOVERY_STABILIZING")
        status = "PLAUSIBILITY_WARNING" if any(w in flags for w in self.warnings) else ("PLAUSIBILITY_PENDING" if flags else "PLAUSIBILITY_OK")
        return status, ";".join(flags), self.streak, dt, *values


class TransitionConfirmation:
    """D + R2: tolerate one valid noncandidate for REACHED; single FLEXION after excessive gap."""
    def __init__(self):
        self.recovering = False
        self.reset()

    def reset(self):
        self.skipped = False
        self.key = None
        self.samples = []

    def update(self, key, elapsed, angle):
        if self.recovering and key == "FLEXION" and angle is not None:
            self.recovering = False
            self.reset()
            return [(elapsed, angle)]
        if key is None and angle is not None and self.key == "REACHED" and not self.skipped:
            self.skipped = True
            return None
        if key is None:
            self.reset()
            return None
        if key != self.key:
            self.reset()
            self.key = key
        self.samples.append((elapsed, angle))
        if len(self.samples) >= CONFIRMATION_FRAMES:
            confirmed = self.samples[:]
            self.reset()
            return confirmed
        return None


def transition_candidate(stage, angle):
    if angle is None:
        return None
    if stage == "WAITING_FOR_FLEXION" and angle <= FLEXION_THRESHOLD:
        return "FLEXION"
    if stage == "FLEXED" and angle >= EXTENSION_START_THRESHOLD:
        return "START"
    if stage == "EXTENDING":
        if angle >= EXTENSION_THRESHOLD:
            return "REACHED"
        if angle <= FLEXION_THRESHOLD:
            return "INCOMPLETE"
    if stage == "EXTENDED" and angle <= FLEXION_THRESHOLD:
        return "COMPLETE"
    return None


def calculate_angle(a, b, c, width, height):
    ba = ((a.x - b.x) * width, (a.y - b.y) * height)
    bc = ((c.x - b.x) * width, (c.y - b.y) * height)
    magnitude = math.hypot(*ba) * math.hypot(*bc)
    if magnitude < 1e-8:
        return None
    cosine = (ba[0] * bc[0] + ba[1] * bc[1]) / magnitude
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


class ScreenshotWorker:
    def __init__(self):
        self.pending = queue.Queue(maxsize=16)
        self.saved = self.failed = self.dropped = 0
        self.worker = threading.Thread(target=self.run)
        self.worker.start()

    def run(self):
        while True:
            item = self.pending.get()
            if item is None:
                return
            path, frame = item
            try:
                if not cv2.imwrite(str(path), frame):
                    raise OSError("imwrite returned false")
                self.saved += 1
            except Exception as exc:
                self.failed += 1
                print("Screenshot failed:", path, exc)

    def add(self, path, frame):
        try:
            self.pending.put_nowait((path, frame.copy()))
        except queue.Full:
            self.dropped += 1
            print("Screenshot queue full:", path)

    def close(self):
        self.pending.put(None)
        self.worker.join()



class LiveCamera:
    def __init__(self, index):
        self.cap = cv2.VideoCapture(index)
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.latest = None
        self.seq = 0
        self.used = 0
        self.failed = False
        self.thread = None
        if self.cap.isOpened():
            self.thread = threading.Thread(target=self.capture, daemon=True)
            self.thread.start()
    def isOpened(self):
        return self.cap.isOpened()
    def capture(self):
        try:
            while not self.stop.is_set():
                ok, frame = self.cap.read()
                with self.condition:
                    if not ok:
                        self.failed = True
                        self.condition.notify_all()
                        break
                    self.seq += 1
                    self.latest = (self.seq, time.monotonic(), frame)
                    self.condition.notify_all()
        finally:
            self.cap.release()
    def read(self):
        with self.condition:
            self.condition.wait_for(lambda: self.failed or self.stop.is_set() or self.seq > self.used, timeout=3)
            if self.failed or self.stop.is_set() or self.seq <= self.used:
                return False, None, time.monotonic()
            self.used, stamp, frame = self.latest
            return True, frame.copy(), stamp
    def release(self):
        self.stop.set()
        with self.condition:
            self.condition.notify_all()
        if self.thread:
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                raise RuntimeError("Camera thread did not stop")
        else:
            self.cap.release()

class Preview:
    def __init__(self):
        self.camera = None
        self.analysis = None
        self.keys = queue.Queue()
        self.done = threading.Event()
        self.error = None
        self.display_count = 0
        self.display_start = None
        self.display_end = None
        self.quit_requested = threading.Event()
    def key(self):
        if self.quit_requested.is_set():
            return ord('q')
        try:
            return self.keys.get_nowait()
        except queue.Empty:
            return 255
    def run(self):
        def worker():
            try:
                main(self)
            except BaseException as exc:
                self.error = exc
            finally:
                self.done.set()
        thread = threading.Thread(target=worker)
        thread.start()
        last_seq = 0
        last_analysis = None
        try:
            while not self.done.is_set():
                camera = self.camera
                packet = camera.latest if camera is not None else None
                if packet is not None and packet[0] != last_seq:
                    last_seq, _, raw = packet
                    image = cv2.flip(raw, 1)
                    cv2.putText(image, "LIVE PREVIEW - no pose overlay", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (0,255,255), 1)
                    cv2.imshow("V45K - Live preview", image)
                    now = time.monotonic()
                    if self.display_start is None:
                        self.display_start = now
                    self.display_end = now
                    self.display_count += 1
                analysis = self.analysis
                if analysis is not None and analysis is not last_analysis:
                    last_analysis = analysis
                    cv2.imshow("V45K - Analyzed frame", analysis)
                if packet is not None:
                    key = cv2.waitKey(10) & 0xff
                    if key == ord('q'):
                        self.quit_requested.set()
                    elif key == ord('s'):
                        self.keys.put(key)
                else:
                    time.sleep(.03)
        finally:
            self.quit_requested.set()
            thread.join()
            cv2.destroyAllWindows()
        if self.display_start is not None and self.display_end > self.display_start:
            print(f"V45K preview FPS (whole preview session): {(self.display_count-1)/(self.display_end-self.display_start):.2f}")
        if self.error is not None:
            raise self.error

def main(preview):
    def positive_number(prompt):
        while True:
            try:
                value = float(input(prompt).strip().replace(",", "."))
                if math.isfinite(value) and value > 0:
                    return value
            except ValueError:
                pass
            print("Enter a positive measured number.")

    camera_distance_cm = positive_number("Camera distance (cm): ")
    camera_height_cm = positive_number("Camera height from floor (cm): ")
    camera_side = input("Camera side relative to participant (LEFT/RIGHT): ").strip().upper()
    while camera_side not in ("LEFT", "RIGHT"):
        camera_side = input("Enter LEFT or RIGHT: ").strip().upper()
    lighting = input("Lighting description: ").strip()
    while not lighting:
        lighting = input("Describe lighting: ").strip()
    clothing = input("Clothing (e.g. SHORTS): ").strip().upper() or "UNSPECIFIED"
    measurement_method = input("Distance/height method (ESTIMATED/MEASURED): ").strip().upper()
    while measurement_method not in ("ESTIMATED", "MEASURED"):
        measurement_method = input("Enter ESTIMATED or MEASURED: ").strip().upper()
    initial_leg = input("Initial leg (LEFT/RIGHT): ").strip().upper()
    while initial_leg not in ("LEFT", "RIGHT"):
        initial_leg = input("Enter LEFT or RIGHT: ").strip().upper()
    def yes_no(prompt):
        while True:
            answer = input(prompt).strip().upper()
            if answer in ("Y", "N"):
                return answer == "Y"
            print("Enter Y or N.")
    capture_enabled = yes_no("Save automatic screenshots? (Y/N): ")
    video_mode = input("Video mode OFF/OVERLAY/RAW/BOTH [OFF]: ").strip().upper() or "OFF"
    while video_mode not in ("OFF", "OVERLAY", "RAW", "BOTH"):
        video_mode = input("Enter OFF, OVERLAY, RAW or BOTH: ").strip().upper()
    video_enabled = video_mode != "OFF"
    models = {"1": "lite", "2": "full", "3": "heavy"}
    model_choice = input("Model: 1=Lite, 2=Full, 3=Heavy [2]: ").strip() or "2"
    while model_choice not in models:
        model_choice = input("Enter 1, 2 or 3: ").strip()
    model_name = models[model_choice]
    model_path = f"pose_landmarker_{model_name}.task"
    if not Path(model_path).is_file():
        raise SystemExit(f"Missing model: {model_path}")
    window = 1
    print("Smoothing window: 1 (E3 selected)")
    inference_modes = {"1": None, "2": (480, 360), "3": (320, 240)}
    mode = input("Inference resolution: 1=Native, 2=480x360, 3=320x240 [3]: ").strip() or "3"
    while mode not in inference_modes:
        mode = input("Enter 1, 2 or 3: ").strip()
    inference_size = inference_modes[mode]
    inference_resolution = ""
    camera_resolution = ""
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)
    cap = LiveCamera(0)
    preview.camera = cap
    if not cap.isOpened():
        landmarker.close()
        raise SystemExit("ERROR: Cannot open webcam.")

    selected_leg = initial_leg
    angle_history = deque(maxlen=window)
    repetitions = 0
    stage = "WAITING_FOR_FLEXION"
    confirmation = TransitionConfirmation()
    rep_start = None
    peak_frame = None
    rep_max_angle = None
    rep_total_frames = 0
    rep_valid_frames = 0
    last_duration = None
    last_quality_score = None
    last_valid_time = None
    previous_observation = None
    observation_intervals = deque(maxlen=20)
    gap_limit = 0.5
    tracking_lost = False
    tracking_gap_reported = False
    event_counts = {}
    quality_results = []
    session_results = []
    reset_count = 0
    feedback_message = "READY - Bend your knee to begin"
    feedback_until = 0.0

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    screenshot_dir = Path("Screenshots") / f"PROFILE_V45K_{stamp}"
    if capture_enabled:
        screenshot_dir.mkdir(parents=True, exist_ok=True)
    video_path = Path("Videos") / f"knee_session_profile_v45k_{stamp}.mp4"
    video = RecordingGroup(video_mode, stamp) if video_enabled else None
    if video:
        video_path = video.primary.path
    screenshots = ScreenshotWorker() if capture_enabled else None
    failed_capture_count = 0
    fps_times = deque(maxlen=20)
    processed_frames = 0
    last_elapsed = 0.0
    diagnostic_filename = f"knee_diagnostic_profile_v45k_{stamp}.csv"
    scores_filename = f"knee_quality_scores_profile_v45k_{stamp}.csv"
    diagnostic_header = [
        "time_seconds", "selected_leg", "raw_angle", "smoothed_angle",
        "landmarks_visible", "stage", "repetitions", "rep_completed",
        "rep_duration_seconds", "tracking_gap_seconds", "events",
        "quality_score", "rep_max_angle", "rep_tracking_ratio", "score_version", "hip_visibility", "knee_visibility", "ankle_visibility", "live_fps", "adaptive_gap_limit_seconds",
    ]
    scores_header = [
        "time_seconds", "leg", "repetition", "max_angle", "duration_seconds",
        "tracking_ratio", "amplitude_score", "duration_score", "tracking_score",
        "total_score", "total_frames", "valid_frames", "score_version",
        "movement_quality_score", "tracking_validity_percent", "legacy_amplitude_score", "legacy_duration_score", "legacy_tracking_score", "legacy_total_score", "legacy_score_version",
    ]

    def log_event(event, elapsed, details=""):
        event_counts[event] = event_counts.get(event, 0) + 1
        print(f"[{elapsed:.2f}s] {selected_leg}: {event} {details}")

    def clear_rep_data():
        nonlocal rep_max_angle, rep_total_frames, rep_valid_frames, peak_frame
        peak_frame = None
        rep_max_angle = None
        rep_total_frames = 0
        rep_valid_frames = 0

    frame_end = 0.0
    profile_rows = []
    warmup_seconds = 10
    benchmark_seconds = 60
    start_time = time.monotonic()
    model_origin = start_time
    phase = "SETUP"
    armed = False
    ready_since = None
    warmup_start = None
    measurement_start = None
    measurement_completed = False
    measurement_duration = 0.0
    termination_reason = "NOT_STARTED"
    print("Press S to arm, then sit with your knee bent. Q quits.")
    last_timestamp = -1
    print("Diagnostic recording:", diagnostic_filename)
    print("Quality scores recording:", scores_filename)
    summary_filename = f"knee_session_summary_profile_v45k_{stamp}.csv"

    pose_log_path = f"knee_pose_diagnostics_v45h_{stamp}.csv"
    pose_header = ["session_seconds", "phase", "armed", "leg", "model", "resolution", "pose_count", "status", "reasons", "raw_angle", *[f"{joint}_{field}" for joint in ("hip", "knee", "ankle") for field in ("x", "y", "visibility")], "plausibility_status", "plausibility_flags", "stable_streak", "comparison_dt", *PlausibilityMonitor.fields]
    try:
        logger = AsyncCSVLogger({
            "pose": (pose_log_path, pose_header),
            "diagnostic": (diagnostic_filename, diagnostic_header),
            "quality": (scores_filename, scores_header),
        })
    except BaseException:
        if screenshots is not None:
            screenshots.close()
        if video is not None:
            video.close()
        cap.release()
        landmarker.close()
        raise
    print("CSV logging: asynchronous buffered")
    plausibility = PlausibilityMonitor()
    previous_status = None
    print("All-phase pose diagnostics:", pose_log_path)
    try:
        while True:
            if phase == "MEASURING" and time.monotonic() - measurement_start >= benchmark_seconds:
                measurement_completed = True
                termination_reason = "TIME_LIMIT"
                break
            tick = time.perf_counter()
            marks = [tick]
            success, frame, capture_time = cap.read()
            marks.append(time.perf_counter())
            if not success:
                termination_reason = "CAMERA_READ_FAILED"
                logger.write("pose", [round(time.monotonic()-model_origin, 6), phase, armed, selected_leg, model_name, inference_resolution, "", "CAMERA_READ_FAILED", "cap.read returned false", "", *([""]*9), "TRACKING_INVALID", "CAMERA_READ_FAILED", 0, "", *([""]*6)])
                print("ERROR: Cannot read webcam frame.")
                break

            raw_frame = frame.copy() if phase == "MEASURING" and video_mode in ("RAW", "BOTH") else None
            height, width = frame.shape[:2]
            camera_resolution = f"{width}x{height}"
            inference_frame = (cv2.resize(frame, inference_size, interpolation=cv2.INTER_AREA)
                               if inference_size is not None else frame)
            ih, iw = inference_frame.shape[:2]
            inference_resolution = f"{iw}x{ih}"
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(inference_frame, cv2.COLOR_BGR2RGB),
            )
            timestamp = max(int((capture_time - model_origin) * 1000), last_timestamp + 1)
            last_timestamp = timestamp
            marks.append(time.perf_counter())
            result = landmarker.detect_for_video(mp_image, timestamp)
            marks.append(time.perf_counter())
            elapsed = time.monotonic() - start_time
            if phase == "MEASURING":
                processed_frames += 1
            fps_times.append(elapsed)
            live_fps = (len(fps_times)-1)/(fps_times[-1]-fps_times[0]) if len(fps_times)>1 and fps_times[-1]>fps_times[0] else 0.0
            visibility = [None, None, None]
            if phase == "MEASURING":
                last_elapsed = elapsed

            raw_angle = None
            smoothed_angle = None
            landmarks_visible = False
            rep_completed = False
            completed_duration = None
            tracking_gap = None
            completed_max_angle = None
            completed_tracking_ratio = None
            completed_score = None
            events = []

            pose_count = len(result.pose_landmarks or [])
            pose_status = "NO_POSE_DETECTED"
            pose_reasons = []
            pose_coords = [""] * 9
            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                hip, knee, ankle = [landmarks[i] for i in LEG_LANDMARKS[selected_leg]]
                points = [hip, knee, ankle]
                visibility = [p.visibility for p in points]
                pose_coords = [v for p in points for v in (p.x, p.y, p.visibility)]
                for name, p in zip(("HIP", "KNEE", "ANKLE"), points):
                    if p.visibility is None or not p.visibility > VISIBILITY_THRESHOLD:
                        pose_reasons.append(name + ":LOW_VISIBILITY")
                    if not (0 <= p.x <= 1 and 0 <= p.y <= 1):
                        pose_reasons.append(name + ":OUT_OF_BOUNDS")
                landmarks_visible = all(
                    p.visibility is not None
                    and p.visibility > VISIBILITY_THRESHOLD
                    and 0 <= p.x <= 1 and 0 <= p.y <= 1
                    for p in points
                )
                if landmarks_visible:
                    raw_angle = calculate_angle(hip, knee, ankle, width, height)
                    if raw_angle is not None:
                        coords = [(int(p.x * width), int(p.y * height)) for p in points]
                        cv2.line(frame, coords[0], coords[1], (0, 255, 0), 3)
                        cv2.line(frame, coords[1], coords[2], (0, 255, 0), 3)
                        for point in coords:
                            cv2.circle(frame, point, 7, (0, 0, 255), -1)

            if pose_count:
                pose_status = ("LANDMARK_REJECTED" if not landmarks_visible else
                               "ANGLE_UNAVAILABLE" if raw_angle is None else "TRACKING_OK")
                if pose_status == "ANGLE_UNAVAILABLE":
                    pose_reasons.append("ANGLE_CALCULATION_FAILED")
            pose_time = time.monotonic()-model_origin
            plausibility_result = plausibility.update(pose_time, (phase, selected_leg, width, height, inference_resolution), raw_angle if pose_status == "TRACKING_OK" else None, pose_coords, width, height)
            logger.write("pose", [round(pose_time, 6), phase, armed, selected_leg, model_name, inference_resolution, pose_count, pose_status, ";".join(pose_reasons), raw_angle, *pose_coords, *plausibility_result])
            status_key = (phase, pose_status, tuple(pose_reasons))
            if status_key != previous_status:
                print(f"[POSE {phase}] {pose_status} {';'.join(pose_reasons)}")
                previous_status = status_key
            marks.append(time.perf_counter())
            if phase != "MEASURING":
                now = time.monotonic()
                ready = raw_angle is not None and raw_angle <= FLEXION_THRESHOLD
                smoothed_angle = raw_angle
                if phase == "SETUP" and armed:
                    if ready:
                        if ready_since is None:
                            ready_since = now
                        elif now - ready_since >= 2.0:
                            phase = "WARMUP"
                            warmup_start = now
                    else:
                        ready_since = None
                elif phase == "WARMUP":
                    if not ready:
                        phase = "SETUP"
                        ready_since = None
                    elif now - warmup_start >= warmup_seconds:
                        # Begin on the next frame; discard all preview state.
                        phase = "START_PENDING"
                marks.extend([time.perf_counter()] * 3)
            else:
                # Estimate cadence from previous observations, not the current stall.
                gap_limit = min(1.5, max(0.5, 3 * statistics.median(observation_intervals))) if observation_intervals else 0.5
                if previous_observation is not None:
                    interval = elapsed - previous_observation
                    if interval > 0.5:
                        events.append("PROCESSING_DELAY")
                    if interval > gap_limit:
                        confirmation.reset()
                        events.append("OBSERVATION_GAP")
                    if 0 < interval <= gap_limit:
                        observation_intervals.append(interval)
                previous_observation = elapsed
                if raw_angle is None:
                    confirmation.reset()
                    angle_history.clear()
                    if not tracking_lost:
                        tracking_lost = True
                        tracking_gap_reported = False
                        events.append("TRACKING_LOST")
                else:
                    was_tracking_lost = tracking_lost
                    if tracking_lost:
                        events.append("TRACKING_RECOVERED")
                        tracking_lost = False
                    if last_valid_time is not None:
                        tracking_gap = elapsed - last_valid_time
                        if tracking_gap > gap_limit and not tracking_gap_reported:
                            events.append("TRACKING_GAP_EXCEEDED" if was_tracking_lost else "OBSERVATION_GAP_EXCEEDED")
                            if stage in ("EXTENDING", "EXTENDED"):
                                events.append("REPETITION_ABORTED")
                                feedback_message = "Tracking interrupted - Retry"
                                feedback_until = elapsed + 2.5
                            stage = "WAITING_FOR_FLEXION"
                            confirmation.reset()
                            rep_start = None
                            clear_rep_data()
                            angle_history.clear()
                            tracking_gap_reported = True
                            confirmation.recovering = True
                    last_valid_time = elapsed
                    angle_history.append(raw_angle)
                    smoothed_angle = sum(angle_history) / len(angle_history)

                marks.append(time.perf_counter())
                # Cancel an interrupted attempt immediately, even before tracking recovers.
                if (
                    raw_angle is None and last_valid_time is not None
                    and elapsed - last_valid_time > gap_limit
                    and not tracking_gap_reported
                ):
                    events.append("TRACKING_GAP_EXCEEDED" if tracking_lost or raw_angle is None else "OBSERVATION_GAP_EXCEEDED")
                    if stage in ("EXTENDING", "EXTENDED"):
                        events.append("REPETITION_ABORTED")
                        feedback_message = "Tracking interrupted - Retry"
                        feedback_until = elapsed + 2.5
                    stage = "WAITING_FOR_FLEXION"
                    confirmation.reset()
                    rep_start = None
                    clear_rep_data()
                    tracking_gap_reported = True
                    confirmation.recovering = True

                # Count processed frames and frames with a valid knee angle.
                if stage in ("EXTENDING", "EXTENDED"):
                    rep_total_frames += 1
                    if smoothed_angle is not None:
                        rep_valid_frames += 1
                        rep_max_angle = (
                            smoothed_angle if rep_max_angle is None
                            else max(rep_max_angle, smoothed_angle)
                        )

                candidate = transition_candidate(stage, smoothed_angle)
                confirmed = confirmation.update(candidate, elapsed, smoothed_angle)
                if candidate is not None and confirmed is None:
                    events.append("PENDING_" + candidate)
                if confirmed is not None:
                    if stage == "WAITING_FOR_FLEXION":
                        if smoothed_angle <= FLEXION_THRESHOLD:
                            stage = "FLEXED"
                            events.append("FLEXION_DETECTED")

                    elif stage == "FLEXED":
                        if candidate == "START":
                            clear_rep_data()
                            rep_start = confirmed[0][0]
                            stage = "EXTENDING"
                            rep_total_frames = len(confirmed)
                            rep_valid_frames = len(confirmed)
                            rep_max_angle = max(a for _, a in confirmed)
                            events.append("EXTENSION_STARTED")
                            if all(a >= EXTENSION_THRESHOLD for _, a in confirmed):
                                stage = "EXTENDED"
                                events.append("EXTENSION_REACHED")
                            elif smoothed_angle >= EXTENSION_THRESHOLD:
                                confirmation.update("REACHED", elapsed, smoothed_angle)

                    elif stage == "EXTENDING":
                        if smoothed_angle >= EXTENSION_THRESHOLD:
                            stage = "EXTENDED"
                            events.append("EXTENSION_REACHED")
                        elif smoothed_angle <= FLEXION_THRESHOLD:
                            stage = "FLEXED"
                            rep_start = None
                            clear_rep_data()
                            events.append("EXTENSION_NOT_REACHED")
                            feedback_message = "Incomplete extension - Try again"
                            feedback_until = elapsed + 2.5

                    elif stage == "EXTENDED":
                        if smoothed_angle <= FLEXION_THRESHOLD:
                            repetitions += 1
                            rep_completed = True
                            completed_duration = confirmed[0][0] - rep_start if rep_start is not None else None
                            last_duration = completed_duration
                            completed_max_angle = rep_max_angle
                            rep_total_frames -= len(confirmed) - 1
                            rep_valid_frames -= len(confirmed) - 1
                            completed_tracking_ratio = (
                                rep_valid_frames / rep_total_frames
                                if rep_total_frames > 0 else 0.0
                            )
                            completed_score = calculate_quality_score(
                                max_angle=completed_max_angle,
                                duration=completed_duration,
                                tracking_ratio=completed_tracking_ratio,
                            )
                            legacy = legacy_score(completed_max_angle, completed_duration, completed_tracking_ratio)
                            last_quality_score = completed_score
                            if completed_score is not None:
                                row = {
                                    "time_seconds": round(elapsed, 3),
                                    "leg": selected_leg,
                                    "repetition": repetitions,
                                    "max_angle": round(completed_max_angle, 2),
                                    "duration_seconds": round(completed_duration, 3),
                                    "tracking_ratio": round(completed_tracking_ratio, 6),
                                    **completed_score,
                                    "legacy_total_score": legacy["total_score"] if legacy else None,
                                }
                                quality_results.append(row)
                                session_results.append(row)
                                logger.write("quality", [
                                    row["time_seconds"], row["leg"], row["repetition"],
                                    row["max_angle"], row["duration_seconds"],
                                    row["tracking_ratio"], row["amplitude_score"],
                                    row["duration_score"], row["tracking_score"],
                                    row["total_score"], rep_total_frames, rep_valid_frames, SCORE_VERSION,
                                    row["movement_quality_score"], row["tracking_validity_percent"],
                                    *[legacy[k] if legacy else "" for k in ("amplitude_score", "duration_score", "tracking_score", "total_score")], LEGACY_VERSION,
                                ])
                                if capture_enabled and peak_frame is not None:
                                    image_path = screenshot_dir / f"rep_{len(session_results):03d}_{selected_leg}_{completed_max_angle:.2f}deg.png"
                                    try:
                                        cv2.putText(peak_frame, f"GES: {row['total_score']}/100", (18, min(height-65, 375)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90,235,130), 2, cv2.LINE_AA)
                                        screenshots.add(image_path, peak_frame)
                                    except cv2.error as exc:
                                        print("WARNING: Screenshot failed:", exc)
                                print(f"REP {repetitions} | GES: {row['total_score']}/100 | MQS: {row['movement_quality_score']}/100 | Tracking: {row['tracking_validity_percent']}% | V4: {row['legacy_total_score']}")
                            stage = "FLEXED"
                            rep_start = None
                            clear_rep_data()
                            events.append("REPETITION_COMPLETED")
                            feedback_message = "Good extension - Rep completed!"
                            feedback_until = elapsed + 2.5

                marks.append(time.perf_counter())
                for event in events:
                    log_event(event, elapsed, f"angle={smoothed_angle}")

                logger.write("diagnostic", [
                    round(elapsed, 3), selected_leg,
                    round(raw_angle, 2) if raw_angle is not None else "",
                    round(smoothed_angle, 2) if smoothed_angle is not None else "",
                    landmarks_visible, stage, repetitions, rep_completed,
                    round(completed_duration, 3) if completed_duration is not None else "",
                    round(tracking_gap, 3) if tracking_gap is not None else "",
                    ";".join(events),
                    completed_score["total_score"] if completed_score is not None else "",
                    round(completed_max_angle, 2) if completed_max_angle is not None else "",
                    round(completed_tracking_ratio, 6) if completed_tracking_ratio is not None else "", SCORE_VERSION,
                    *[round(v, 4) if v is not None else "" for v in visibility], round(live_fps, 3), round(gap_limit, 3),
                ])

                marks.append(time.perf_counter())
            # ---------- PRESENTATION INTERFACE ----------
            # Presentation overlay retained from V2.
            frame = cv2.flip(frame, 1)

            def draw_label(message, x, y, scale=0.65, color=(255, 255, 255),
                           thickness=2):
                cv2.putText(frame, message, (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                            thickness, cv2.LINE_AA)

            draw_label("SMART REHABILITATION", 18, 33, 0.72,
                       (120, 230, 255))
            draw_label(f"LEG: {selected_leg}", 18, 72, 0.63)
            draw_label(f"REPS: {repetitions}", 18, 125, 1.15,
                       (90, 235, 130), 3)
            angle_label = (f"KNEE ANGLE: {smoothed_angle:.1f} deg"
                           if smoothed_angle is not None else "KNEE ANGLE: --")
            draw_label(angle_label, 18, 164, 0.65)
            score_label = (
                f"LAST GES: {last_quality_score['total_score']}/100"
                if last_quality_score is not None else "LAST GES: --"
            )
            draw_label(score_label, 18, 201, 0.58, (120, 230, 255))
            draw_label(f"PHASE: {stage.replace('_', ' ')}", 18, 238, 0.52)
            duration_label = (
                f"LAST DURATION: {last_duration:.2f} s"
                if last_duration is not None else "LAST DURATION: --"
            )
            draw_label(duration_label, 18, 270, 0.53)

            if phase != "MEASURING" and raw_angle is not None:
                status = "TRACKING READY" if raw_angle <= FLEXION_THRESHOLD else "Bend knee for start"
                status_color = (90,235,130)
            elif raw_angle is None:
                status = "TRACKING LOST - Show full leg"
                status_color = (50, 70, 255)
            elif elapsed < feedback_until:
                status = feedback_message
                status_color = ((90, 235, 130)
                                if status.startswith("Good") else (0, 190, 255))
            elif stage == "WAITING_FOR_FLEXION":
                status = "Bend your knee to begin"
                status_color = (0, 190, 255)
            elif stage == "FLEXED":
                status = "Extend your knee"
                status_color = (0, 190, 255)
            elif stage == "EXTENDING":
                status = "Keep extending"
                status_color = (0, 190, 255)
            else:
                status = "Extension reached - Bend back"
                status_color = (90, 235, 130)

            # Keep feedback inside the upper information panel.
            # No opaque banner across the lower leg or ankle.
            draw_label(status, 18, 310, 0.51, status_color)
            draw_label("S: Arm start  Q: Quit",
                       max(5, width-180), 76, 0.43)

            if (phase == "MEASURING" and capture_enabled and stage in ("EXTENDING", "EXTENDED")
                    and smoothed_angle is not None and smoothed_angle == rep_max_angle):
                peak_frame = frame.copy()
                cv2.putText(peak_frame, f"PEAK - REP {repetitions + 1}",
                            (18, min(height - 40, 345)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (90, 235, 130), 2, cv2.LINE_AA)

            draw_label(f"FPS: {live_fps:.1f} | t={elapsed:.2f}s", max(5, width-180), 97, 0.43)
            vis_text = " ".join(f"{name}:{v:.2f}" if v is not None else f"{name}:--" for name,v in zip(("H","K","A"),visibility))
            draw_label(vis_text, max(5, width-180), 118, 0.43)
            if phase == "MEASURING" and capture_enabled and any(e in events for e in ("EXTENSION_NOT_REACHED", "REPETITION_ABORTED")):
                failed_capture_count += 1
                reason = "ABORTED" if "REPETITION_ABORTED" in events else "INCOMPLETE"
                failure_path = screenshot_dir / f"failed_{failed_capture_count:03d}_{selected_leg}_{reason}.png"
                screenshots.add(failure_path, frame)
            diagnostic_label = "CAM OK | " + pose_status
            cv2.putText(frame, diagnostic_label, (8, height-12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 3, cv2.LINE_AA)
            cv2.putText(frame, diagnostic_label, (8, height-12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90,235,130) if pose_status == "TRACKING_OK" else (0,180,255), 1, cv2.LINE_AA)
            if phase == "SETUP":
                phase_text = ("ARMED - Sit and bend knee" if armed else "SETUP - Press S when ready")
            elif phase == "WARMUP":
                phase_text = f"WARMUP: {max(0, math.ceil(warmup_seconds - (time.monotonic()-warmup_start)))} s - Stay still"
            elif phase == "START_PENDING":
                phase_text = "START - Begin repetitions"
            else:
                phase_text = f"MEASURING: {max(0, math.ceil(benchmark_seconds - elapsed))} s left"
            # Compact outlined text, no opaque background over the leg.
            phase_text = phase_text.replace(" - Stay still", "").replace(" - Begin repetitions", "")
            phase_scale = 0.48
            tw = cv2.getTextSize(phase_text, cv2.FONT_HERSHEY_SIMPLEX, phase_scale, 1)[0][0]
            phase_pos = (max(5, width - tw - 10), 53)
            cv2.putText(frame, phase_text, phase_pos, cv2.FONT_HERSHEY_SIMPLEX, phase_scale, (0,0,0), 3, cv2.LINE_AA)
            cv2.putText(frame, phase_text, phase_pos, cv2.FONT_HERSHEY_SIMPLEX, phase_scale, (90,235,130) if phase == "MEASURING" else (0,220,255), 1, cv2.LINE_AA)
            marks.append(time.perf_counter())
            if phase == "MEASURING" and video is not None:
                cv2.putText(frame, f"SESSION {elapsed:.2f}s", (max(5, width - 210), 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
                video.add(frame, raw_frame, elapsed, capture_time - start_time, processed_frames)
            marks.append(time.perf_counter())
            preview.analysis = frame
            key = preview.key()
            marks.append(time.perf_counter())
            frame_end = time.monotonic() - start_time
            if phase == "MEASURING":
                profile_rows.append([round(elapsed, 6), int(raw_angle is not None), *[(b-a)*1000 for a,b in zip(marks, marks[1:])], (marks[-1]-marks[0])*1000])
                measurement_duration = frame_end
                if frame_end >= benchmark_seconds:
                    measurement_completed = True
                    termination_reason = "TIME_LIMIT"
                    break
            if key == ord("q"):
                termination_reason = "USER_QUIT"
                break
            if phase == "SETUP" and key == ord("s"):
                armed = True
                ready_since = None
            if phase == "START_PENDING":
                phase = "MEASURING"
                start_time = measurement_start = time.monotonic()
                fps_times.clear()
                confirmation.recovering = False
                confirmation.reset()
                angle_history.clear()
                print("MEASURING - Start repetitions now (60 seconds).")

    finally:
        logging_error = None
        unfinished = int(stage in ("EXTENDING", "EXTENDED"))
        try:
            if unfinished:
                log_event("ATTEMPT_UNFINISHED_AT_STOP", last_elapsed, termination_reason)
                logger.write("diagnostic", [round(last_elapsed,3), selected_leg, "", "", "", stage, repetitions, False, "", "", "ATTEMPT_UNFINISHED_AT_STOP", "", "", "", SCORE_VERSION, "", "", "", "", ""])
        except Exception as exc:
            logging_error = exc
        close_start = time.perf_counter()
        try:
            logger.close()
        except Exception as exc:
            logging_error = exc
        close_ms = (time.perf_counter() - close_start) * 1000
        logging_ok = logging_error is None and logger.accepted == logger.written
        print("CSV accepted:", logger.accepted)
        print("CSV written:", logger.written)
        print("CSV close ms:", round(close_ms, 3))
        print("CSV integrity (row counts and successful close):", logging_ok)
        if not logging_ok:
            print("ERROR: CSV output may be incomplete:", repr(logging_error))
            termination_reason = "CSV_LOGGING_FAILED"
        cleanup_errors = []
        for cleanup in ([screenshots.close] if screenshots else []) + ([video.close] if video else []) + [cap.release, landmarker.close]:
            try:
                cleanup()
            except Exception as exc:
                cleanup_errors.append(exc)
                print("Cleanup error:", repr(exc))
        if screenshots is not None:
            print("Screenshots saved/failed/dropped:", screenshots.saved, screenshots.failed, screenshots.dropped)
        if video is not None:
            print("Video:", video_path if video.frames else "No video frames saved")
        print("\n--- SESSION SUMMARY ---")
        print("Final repetitions:", repetitions)
        print("Total scored repetitions (all resets):", len(session_results))
        print("Counter resets:", reset_count)
        completed = event_counts.get("REPETITION_COMPLETED", 0)
        incomplete = event_counts.get("EXTENSION_NOT_REACHED", 0)
        aborted = event_counts.get("REPETITION_ABORTED", 0)
        scores = [float(r["total_score"]) for r in session_results]
        average = sum(scores) / len(scores) if scores else None
        attempts = completed + incomplete + aborted + unfinished
        scr = 100 * completed / attempts if attempts else None
        valid_count = sum(row[1] for row in profile_rows)
        validity = 100 * valid_count / len(profile_rows) if profile_rows else None
        mqs = statistics.mean(r["movement_quality_score"] for r in session_results) if session_results else None
        legacy_values = [r["legacy_total_score"] for r in session_results if r["legacy_total_score"] is not None]
        legacy_mean = statistics.mean(legacy_values) if legacy_values else None
        def fmt(v):
            return round(v, 2) if v is not None else ""
        print("Average GES:", fmt(average))
        print("Average MQS:", fmt(mqs))
        print("Average legacy V4:", fmt(legacy_mean))
        print("Session tracking validity (%):", fmt(validity))
        print("Session completion rate (%):", fmt(scr))
        print("Detected attempts:", attempts)
        print("Completed but unscored:", completed - len(session_results))
        with open(summary_filename, "w", newline="", encoding="utf-8") as summary_file:
            summary_writer = csv.writer(summary_file)
            summary_writer.writerow([
                "completed_repetitions_all_resets", "final_counter", "counter_resets",
                "incomplete_attempts", "aborted_attempts", "average_quality_score",
                "quality_score_note",
                "average_mqs", "average_legacy_v4", "session_tracking_validity_percent", "session_valid_observations", "session_total_observations", "session_completion_rate_percent", "detected_attempts", "scored_repetitions", "completed_unscored", "tracking_lost_events", "excessive_gap_events", *DEFAULT_CONFIG.__dataclass_fields__,
                "camera_distance_cm", "camera_height_cm", "camera_side",
                "camera_resolution", "lighting", "clothing", "measurement_method", "initial_leg", "final_leg", "score_version", "screenshots_enabled", "video_requested", "video_status", "video_path", "video_fps", "video_frames", "processed_frames", "processing_fps", "program_version", "video_dropped_inputs", "video_mode", *[f"{k}_{field}" for k in ("overlay", "raw") for field in ("path", "map_path", "frames", "dropped", "accepted", "status", "error")], "unfinished_attempts", "measurement_completed", "measurement_duration_seconds", "termination_reason", "inference_resolution", "inference_mode", "pose_model", "smoothing_window", "screenshots_saved", "screenshots_failed", "screenshots_dropped", "csv_logging_mode", "csv_logging_ok", "csv_close_ms", "csv_logging_error", *[f"csv_{k}_{kind}" for k in ("pose", "diagnostic", "quality") for kind in ("accepted", "written")],
            ])
            summary_writer.writerow([
                completed, repetitions, reset_count, incomplete, aborted,
                round(average, 2) if average is not None else "",
                "Experimental heuristic, not a clinical assessment; tracking validity is not angle accuracy",
                fmt(mqs), fmt(legacy_mean), fmt(validity), valid_count, len(profile_rows), fmt(scr), attempts, len(session_results), completed-len(session_results), event_counts.get("TRACKING_LOST", 0), event_counts.get("TRACKING_GAP_EXCEEDED", 0)+event_counts.get("OBSERVATION_GAP_EXCEEDED", 0), *[getattr(DEFAULT_CONFIG,k) for k in DEFAULT_CONFIG.__dataclass_fields__],
                camera_distance_cm, camera_height_cm, camera_side,
                camera_resolution, lighting, clothing, measurement_method, initial_leg, selected_leg, SCORE_VERSION, capture_enabled, video_enabled,
                ("FAILED" if video.failed else "SAVED" if video.frames else "EMPTY") if video else "DISABLED",
                str(video_path) if video and video.frames else "", video.fps if video else "", video.frames if video else 0,
                processed_frames, round(processed_frames / measurement_duration, 3) if measurement_duration else "", "V4.5-H-profile", video.dropped if video else 0, video_mode, *(video.metadata() if video else ["", "", 0, 0, 0, "DISABLED", ""] * 2), unfinished, measurement_completed, round(measurement_duration,3), termination_reason, inference_resolution, mode, model_name, window, screenshots.saved if screenshots else 0, screenshots.failed if screenshots else 0, screenshots.dropped if screenshots else 0, "ASYNC_BUFFERED", logging_ok, round(close_ms, 3), repr(logging_error) if logging_error else "", *[counts[k] for k in ("pose", "diagnostic", "quality") for counts in (logger.accepted, logger.written)],
            ])
        for event, count in sorted(event_counts.items()):
            print(f"{event}: {count}")
        profile_names = ["webcam", "preprocess", "mediapipe", "angle_and_landmark_drawing", "smoothing_and_gap", "state_machine_and_rep_capture", "event_and_diagnostic_logging", "overlay_and_failure_capture", "video_enqueue", "display_wait", "total"]
        profile_path = f"knee_profile_v45k_{stamp}.csv"
        with open(profile_path, "w", newline="", encoding="utf-8") as pf:
            pw = csv.writer(pf)
            pw.writerow(["elapsed_seconds", "valid_angle", *[n+"_ms" for n in profile_names]])
            pw.writerows(profile_rows)
        print("\n--- PERFORMANCE PROFILE ---")
        print("Warmup: 10 s | Target measurement: 60 s")
        print("Camera resolution:", camera_resolution, "| Inference resolution:", inference_resolution)
        print("Measurement completed:", measurement_completed)
        print("Measurement duration (s):", round(measurement_duration, 3))
        print("Termination reason:", termination_reason)
        print("Unfinished attempts:", unfinished)
        print("Measured frames:", len(profile_rows))
        if profile_rows:
            span = profile_rows[-1][0] - profile_rows[0][0]
            print("Sample timestamp span (s):", round(span, 3))
            print("Processing FPS:", round((len(profile_rows)-1)/span, 3) if span > 0 else "N/A")
            print("Valid angle frames:", sum(row[1] for row in profile_rows))
            for i, name in enumerate(profile_names, 2):
                vals = sorted(row[i] for row in profile_rows)
                print(f"{name:32s} mean={statistics.mean(vals):8.2f} ms | p95={vals[math.ceil(.95*len(vals))-1]:8.2f} ms | max={max(vals):8.2f} ms")
        print("Profile saved to:", profile_path)
        print("Diagnostic path:", diagnostic_filename)
        print("Quality scores path:", scores_filename)
        print("Session summary saved to:", summary_filename)
        if not logging_ok:
            raise RuntimeError("CSV logging failed; session output may be incomplete") from logging_error
        if cleanup_errors:
            raise RuntimeError("Resource cleanup failed") from cleanup_errors[0]


if __name__ == "__main__":
    Preview().run()
