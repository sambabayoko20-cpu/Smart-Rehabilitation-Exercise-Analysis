"""Smart Rehabilitation Exercise Analysis - seated knee extension prototype.

Experimental thresholds and quality score; not a clinical assessment.
Requires quality_score_v4.py and pose_landmarker_lite.task in the same folder.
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

from quality_score_v4 import calculate_quality_score, SCORE_VERSION

MODEL_PATH = "pose_landmarker_lite.task"
SMOOTHING_WINDOW = 5
VISIBILITY_THRESHOLD = 0.5
FLEXION_THRESHOLD = 115
EXTENSION_THRESHOLD = 165
MAX_TRACKING_GAP = 0.5
LEG_LANDMARKS = {"LEFT": (23, 25, 27), "RIGHT": (24, 26, 28)}


def calculate_angle(a, b, c, width, height):
    ba = ((a.x - b.x) * width, (a.y - b.y) * height)
    bc = ((c.x - b.x) * width, (c.y - b.y) * height)
    magnitude = math.hypot(*ba) * math.hypot(*bc)
    if magnitude < 1e-8:
        return None
    cosine = (ba[0] * bc[0] + ba[1] * bc[1]) / magnitude
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


class SyncVideo:
    """Constant-rate MP4 with timestamp-based frame duplication; no audio."""
    def __init__(self, path, fps=15):
        self.path = path
        self.fps = fps
        self.writer = None
        self.previous = None
        self.origin = None
        self.frames = 0
        self.failed = False

    def add(self, frame, elapsed):
        if self.failed:
            return
        try:
            if self.writer is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                h, w = frame.shape[:2]
                self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
                if not self.writer.isOpened():
                    raise RuntimeError("MP4 encoder unavailable")
                self.origin = elapsed
            target = round((elapsed - self.origin) * self.fps)
            while self.frames < target:
                self.writer.write(self.previous)
                self.frames += 1
            if self.frames == target:
                self.writer.write(frame)
                self.frames += 1
            self.previous = frame.copy()
        except (cv2.error, OSError, RuntimeError) as exc:
            print("WARNING: Video recording failed:", exc)
            self.failed = True
            self.close()

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None


class SessionVideo(SyncVideo):
    """Bounded asynchronous encoder; dropped inputs are explicitly counted."""
    def __init__(self, path, fps=15):
        super().__init__(path, fps)
        self.pending = queue.Queue(maxsize=8)
        self.dropped = 0
        self.worker = threading.Thread(target=self._run)
        self.worker.start()

    def _run(self):
        try:
            while True:
                item = self.pending.get()
                if item is None:
                    break
                if not self.failed:
                    try:
                        super().add(*item)
                    except Exception as exc:
                        self.failed = True
                        print("Video worker failed:", exc)
        finally:
            super().close()

    def add(self, frame, elapsed):
        if self.failed:
            return
        try:
            self.pending.put_nowait((frame.copy(), elapsed))
        except queue.Full:
            self.dropped += 1

    def close(self):
        # SyncVideo.add can call close on encoder failure inside the worker.
        if threading.current_thread() is self.worker:
            super().close()
            return
        self.pending.put(None)
        self.worker.join()


def main():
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
    capture_enabled = input("Save automatic screenshots? (Y/N): ").strip().upper() == "Y"
    video_enabled = input("Record session video? (Y/N): ").strip().upper() == "Y"
    camera_resolution = ""
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        landmarker.close()
        raise SystemExit("ERROR: Cannot open webcam.")

    selected_leg = initial_leg
    angle_history = deque(maxlen=SMOOTHING_WINDOW)
    repetitions = 0
    stage = "WAITING_FOR_FLEXION"
    rep_start = None
    peak_frame = None
    rep_max_angle = None
    rep_total_frames = 0
    rep_valid_frames = 0
    last_duration = None
    last_quality_score = None
    last_valid_time = None
    tracking_lost = False
    tracking_gap_reported = False
    event_counts = {}
    quality_results = []
    session_results = []
    reset_count = 0
    feedback_message = "READY - Bend your knee to begin"
    feedback_until = 0.0

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    screenshot_dir = Path("Screenshots") / f"PROFILE_{stamp}"
    if capture_enabled:
        screenshot_dir.mkdir(parents=True, exist_ok=True)
    video_path = Path("Videos") / f"knee_session_profile_{stamp}.mp4"
    video = SessionVideo(video_path) if video_enabled else None
    failed_capture_count = 0
    fps_times = deque(maxlen=20)
    processed_frames = 0
    last_elapsed = 0.0
    diagnostic_filename = f"knee_diagnostic_profile_{stamp}.csv"
    scores_filename = f"knee_quality_scores_profile_{stamp}.csv"
    diagnostic_file = open(diagnostic_filename, "w", newline="", encoding="utf-8")
    scores_file = open(scores_filename, "w", newline="", encoding="utf-8")
    writer = csv.writer(diagnostic_file)
    score_writer = csv.writer(scores_file)
    writer.writerow([
        "time_seconds", "selected_leg", "raw_angle", "smoothed_angle",
        "landmarks_visible", "stage", "repetitions", "rep_completed",
        "rep_duration_seconds", "tracking_gap_seconds", "events",
        "quality_score", "rep_max_angle", "rep_tracking_ratio", "score_version", "hip_visibility", "knee_visibility", "ankle_visibility", "live_fps",
    ])
    score_writer.writerow([
        "time_seconds", "leg", "repetition", "max_angle", "duration_seconds",
        "tracking_ratio", "amplitude_score", "duration_score", "tracking_score",
        "total_score", "total_frames", "valid_frames", "score_version",
    ])

    def log_event(event, elapsed, details=""):
        event_counts[event] = event_counts.get(event, 0) + 1
        print(f"[{elapsed:.2f}s] {selected_leg}: {event} {details}")

    def clear_rep_data():
        nonlocal rep_max_angle, rep_total_frames, rep_valid_frames, peak_frame
        peak_frame = None
        rep_max_angle = None
        rep_total_frames = 0
        rep_valid_frames = 0

    def reset_counter():
        nonlocal repetitions, stage, rep_start, last_duration
        nonlocal last_quality_score, last_valid_time
        nonlocal tracking_lost, tracking_gap_reported, reset_count
        nonlocal feedback_message, feedback_until
        reset_count += 1
        feedback_message = "Counter reset - Ready"
        feedback_until = time.monotonic() - start_time + 2.0
        repetitions = 0
        stage = "WAITING_FOR_FLEXION"
        rep_start = None
        last_duration = None
        last_quality_score = None
        last_valid_time = None
        tracking_lost = False
        tracking_gap_reported = False
        angle_history.clear()
        clear_rep_data()

    frame_end = 0.0
    profile_rows = []
    warmup_seconds = 10
    benchmark_seconds = 60
    start_time = time.monotonic()
    last_timestamp = -1
    print("Diagnostic recording:", diagnostic_filename)
    print("Quality scores recording:", scores_filename)
    summary_filename = f"knee_session_summary_profile_{stamp}.csv"

    try:
        while True:
            tick = time.perf_counter()
            marks = [tick]
            success, frame = cap.read()
            marks.append(time.perf_counter())
            if not success:
                print("ERROR: Cannot read webcam frame.")
                break

            height, width = frame.shape[:2]
            camera_resolution = f"{width}x{height}"
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
            timestamp = max(int((time.monotonic() - start_time) * 1000), last_timestamp + 1)
            last_timestamp = timestamp
            marks.append(time.perf_counter())
            result = landmarker.detect_for_video(mp_image, timestamp)
            marks.append(time.perf_counter())
            elapsed = time.monotonic() - start_time
            processed_frames += 1
            fps_times.append(elapsed)
            live_fps = (len(fps_times)-1)/(fps_times[-1]-fps_times[0]) if len(fps_times)>1 and fps_times[-1]>fps_times[0] else 0.0
            visibility = [None, None, None]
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

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                hip, knee, ankle = [landmarks[i] for i in LEG_LANDMARKS[selected_leg]]
                points = [hip, knee, ankle]
                visibility = [p.visibility for p in points]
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

            marks.append(time.perf_counter())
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
                    if tracking_gap > MAX_TRACKING_GAP and not tracking_gap_reported:
                        events.append("TRACKING_GAP_EXCEEDED")
                        if stage in ("EXTENDING", "EXTENDED"):
                            events.append("REPETITION_ABORTED")
                            feedback_message = "Tracking interrupted - Retry"
                            feedback_until = elapsed + 2.5
                        stage = "WAITING_FOR_FLEXION"
                        rep_start = None
                        clear_rep_data()
                        angle_history.clear()
                        tracking_gap_reported = True
                last_valid_time = elapsed
                angle_history.append(raw_angle)
                smoothed_angle = sum(angle_history) / len(angle_history)

            marks.append(time.perf_counter())
            # Cancel an interrupted attempt immediately, even before tracking recovers.
            if (
                raw_angle is None and last_valid_time is not None
                and elapsed - last_valid_time > MAX_TRACKING_GAP
                and not tracking_gap_reported
            ):
                events.append("TRACKING_GAP_EXCEEDED")
                if stage in ("EXTENDING", "EXTENDED"):
                    events.append("REPETITION_ABORTED")
                    feedback_message = "Tracking interrupted - Retry"
                    feedback_until = elapsed + 2.5
                stage = "WAITING_FOR_FLEXION"
                rep_start = None
                clear_rep_data()
                tracking_gap_reported = True

            # Count processed frames and frames with a valid knee angle.
            if stage in ("EXTENDING", "EXTENDED"):
                rep_total_frames += 1
                if smoothed_angle is not None:
                    rep_valid_frames += 1
                    rep_max_angle = (
                        smoothed_angle if rep_max_angle is None
                        else max(rep_max_angle, smoothed_angle)
                    )

            if smoothed_angle is not None:
                if stage == "WAITING_FOR_FLEXION":
                    if smoothed_angle <= FLEXION_THRESHOLD:
                        stage = "FLEXED"
                        events.append("FLEXION_DETECTED")

                elif stage == "FLEXED":
                    if smoothed_angle > FLEXION_THRESHOLD:
                        clear_rep_data()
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
                        clear_rep_data()
                        events.append("EXTENSION_NOT_REACHED")
                        feedback_message = "Incomplete extension - Try again"
                        feedback_until = elapsed + 2.5

                elif stage == "EXTENDED":
                    if smoothed_angle <= FLEXION_THRESHOLD:
                        repetitions += 1
                        rep_completed = True
                        completed_duration = elapsed - rep_start if rep_start is not None else None
                        last_duration = completed_duration
                        completed_max_angle = rep_max_angle
                        completed_tracking_ratio = (
                            rep_valid_frames / rep_total_frames
                            if rep_total_frames > 0 else 0.0
                        )
                        completed_score = calculate_quality_score(
                            max_angle=completed_max_angle,
                            duration=completed_duration,
                            tracking_ratio=completed_tracking_ratio,
                        )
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
                            }
                            quality_results.append(row)
                            session_results.append(row)
                            score_writer.writerow([
                                row["time_seconds"], row["leg"], row["repetition"],
                                row["max_angle"], row["duration_seconds"],
                                row["tracking_ratio"], row["amplitude_score"],
                                row["duration_score"], row["tracking_score"],
                                row["total_score"], rep_total_frames, rep_valid_frames, SCORE_VERSION,
                            ])
                            if capture_enabled and peak_frame is not None:
                                image_path = screenshot_dir / f"rep_{len(session_results):03d}_{selected_leg}_{completed_max_angle:.2f}deg.png"
                                try:
                                    cv2.putText(peak_frame, f"FINAL SCORE: {row['total_score']}/100", (18, min(height-65, 375)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90,235,130), 2, cv2.LINE_AA)
                                    if not cv2.imwrite(str(image_path), peak_frame):
                                        print("WARNING: Screenshot could not be saved:", image_path)
                                    else:
                                        print("Screenshot saved:", image_path)
                                except cv2.error as exc:
                                    print("WARNING: Screenshot failed:", exc)
                            print(f"REP {repetitions} | Quality Score: {row['total_score']}/100")
                        stage = "FLEXED"
                        rep_start = None
                        clear_rep_data()
                        events.append("REPETITION_COMPLETED")
                        feedback_message = "Good extension - Rep completed!"
                        feedback_until = elapsed + 2.5

            marks.append(time.perf_counter())
            for event in events:
                log_event(event, elapsed, f"angle={smoothed_angle}")

            writer.writerow([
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
                *[round(v, 4) if v is not None else "" for v in visibility], round(live_fps, 3),
            ])

            marks.append(time.perf_counter())
            # ---------- PRESENTATION INTERFACE ----------
            # Presentation overlay retained from V2.
            frame = cv2.flip(frame, 1)
            panel = frame.copy()
            panel_width = min(width, 480)
            cv2.rectangle(panel, (0, 0), (panel_width, min(height, 355)),
                          (25, 30, 42), -1)
            # Dark panel disabled for the reference test setup.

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
                f"LAST QUALITY SCORE: {last_quality_score['total_score']}/100"
                if last_quality_score is not None else "LAST QUALITY SCORE: --"
            )
            draw_label(score_label, 18, 201, 0.58, (120, 230, 255))
            draw_label(f"PHASE: {stage.replace('_', ' ')}", 18, 238, 0.52)
            duration_label = (
                f"LAST DURATION: {last_duration:.2f} s"
                if last_duration is not None else "LAST DURATION: --"
            )
            draw_label(duration_label, 18, 270, 0.53)

            if raw_angle is None:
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
            draw_label("L: Left  R: Right  C: Reset  Q: Quit",
                       18, height - 15, 0.49)

            if (capture_enabled and stage in ("EXTENDING", "EXTENDED")
                    and smoothed_angle is not None and smoothed_angle == rep_max_angle):
                peak_frame = frame.copy()
                cv2.putText(peak_frame, f"PEAK - REP {repetitions + 1}",
                            (18, min(height - 40, 345)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (90, 235, 130), 2, cv2.LINE_AA)

            draw_label(f"FPS: {live_fps:.1f} | t={elapsed:.2f}s", 18, height-75, 0.48)
            vis_text = " ".join(f"{name}:{v:.2f}" if v is not None else f"{name}:--" for name,v in zip(("H","K","A"),visibility))
            draw_label(vis_text, 18, height-48, 0.48)
            if capture_enabled and any(e in events for e in ("EXTENSION_NOT_REACHED", "REPETITION_ABORTED")):
                failed_capture_count += 1
                reason = "ABORTED" if "REPETITION_ABORTED" in events else "INCOMPLETE"
                failure_path = screenshot_dir / f"failed_{failed_capture_count:03d}_{selected_leg}_{reason}.png"
                try:
                    if not cv2.imwrite(str(failure_path), frame):
                        print("WARNING: Failed-attempt screenshot not saved")
                except cv2.error as exc:
                    print("WARNING: Screenshot failed:", exc)
            marks.append(time.perf_counter())
            if video is not None:
                cv2.putText(frame, f"SESSION {elapsed:.2f}s", (max(5, width - 210), 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
                video.add(frame, elapsed)
            marks.append(time.perf_counter())
            cv2.imshow("Smart Rehabilitation - V4.1 Live Demo", frame)
            key = cv2.waitKey(1) & 0xFF
            marks.append(time.perf_counter())
            frame_end = time.monotonic() - start_time
            if elapsed >= warmup_seconds and frame_end <= warmup_seconds + benchmark_seconds:
                profile_rows.append([round(elapsed, 6), int(raw_angle is not None), *[(b-a)*1000 for a,b in zip(marks, marks[1:])], (marks[-1]-marks[0])*1000])
            if key == ord("q") or frame_end >= warmup_seconds + benchmark_seconds:
                break
            if key in (ord("l"), ord("r"), ord("c")):
                new_leg = selected_leg
                if key == ord("l"):
                    new_leg = "LEFT"
                elif key == ord("r"):
                    new_leg = "RIGHT"
                if new_leg != selected_leg or key == ord("c"):
                    selected_leg = new_leg
                    reset_counter()
                    log_event("COUNTER_RESET", elapsed)
                    writer.writerow([
                        round(elapsed, 3), selected_leg, "", "", False,
                        stage, repetitions, False, "", "", "COUNTER_RESET",
                        "", "", "", SCORE_VERSION, "", "", "", "",
                    ])
                    diagnostic_file.flush()

    finally:
        if video is not None:
            video.close()
            print("Video:", video_path if video.frames else "No video frames saved")
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()
        diagnostic_file.close()
        scores_file.close()
        print("\n--- SESSION SUMMARY ---")
        print("Final repetitions:", repetitions)
        print("Total scored repetitions (all resets):", len(session_results))
        print("Counter resets:", reset_count)
        completed = len(session_results)
        incomplete = event_counts.get("EXTENSION_NOT_REACHED", 0)
        aborted = event_counts.get("REPETITION_ABORTED", 0)
        scores = [float(r["total_score"]) for r in session_results]
        average = sum(scores) / len(scores) if scores else None
        print("Average quality score:", f"{average:.1f}/100" if average is not None else "N/A")
        with open(summary_filename, "w", newline="", encoding="utf-8") as summary_file:
            summary_writer = csv.writer(summary_file)
            summary_writer.writerow([
                "completed_repetitions_all_resets", "final_counter", "counter_resets",
                "incomplete_attempts", "aborted_attempts", "average_quality_score",
                "quality_score_note",
                "camera_distance_cm", "camera_height_cm", "camera_side",
                "camera_resolution", "lighting", "clothing", "measurement_method", "initial_leg", "final_leg", "score_version", "screenshots_enabled", "video_requested", "video_status", "video_path", "video_fps", "video_frames", "processed_frames", "processing_fps", "program_version", "video_dropped_inputs",
            ])
            summary_writer.writerow([
                completed, repetitions, reset_count, incomplete, aborted,
                round(average, 2) if average is not None else "",
                "Experimental heuristic, not a clinical assessment",
                camera_distance_cm, camera_height_cm, camera_side,
                camera_resolution, lighting, clothing, measurement_method, initial_leg, selected_leg, SCORE_VERSION, capture_enabled, video_enabled,
                ("FAILED" if video.failed else "SAVED" if video.frames else "EMPTY") if video else "DISABLED",
                str(video_path) if video and video.frames else "", video.fps if video else "", video.frames if video else 0,
                processed_frames, round(processed_frames / last_elapsed, 3) if last_elapsed else "", "V4.1-profile", video.dropped if video else 0,
            ])
        for event, count in sorted(event_counts.items()):
            print(f"{event}: {count}")
        profile_names = ["webcam", "preprocess", "mediapipe", "angle_and_landmark_drawing", "smoothing_and_gap", "state_machine_and_rep_capture", "event_and_diagnostic_logging", "overlay_and_failure_capture", "video_enqueue", "display_wait", "total"]
        profile_path = f"knee_profile_{stamp}.csv"
        with open(profile_path, "w", newline="", encoding="utf-8") as pf:
            pw = csv.writer(pf)
            pw.writerow(["elapsed_seconds", "valid_angle", *[n+"_ms" for n in profile_names]])
            pw.writerows(profile_rows)
        print("\n--- PERFORMANCE PROFILE ---")
        print("Warmup: 10 s | Target measurement: 60 s")
        print("Measurement completed:", last_elapsed >= 69.0 and frame_end >= 70.0 if processed_frames else False)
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
        print("Diagnostic saved to:", diagnostic_filename)
        print("Quality scores saved to:", scores_filename)
        print("Session summary saved to:", summary_filename)


if __name__ == "__main__":
    main()
