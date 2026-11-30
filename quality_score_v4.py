"""Experimental graded scoring for completed knee extensions; not clinical."""
import math

SCORE_VERSION = 'V4.0'
EXTENSION_THRESHOLD = 165.0
FULL_AMPLITUDE_TARGET = 175.0
MIN_DURATION = 1.0
IDEAL_DURATION_START = 2.5
IDEAL_DURATION_END = 4.0
MAX_DURATION = 6.0


def calculate_quality_score(max_angle, duration, tracking_ratio):
    if any(v is None or not math.isfinite(v) for v in (max_angle, duration, tracking_ratio)):
        return None
    if max_angle < EXTENSION_THRESHOLD or duration <= 0 or not 0 <= tracking_ratio <= 1:
        return None
    amplitude = 30 + 20 * min(1, (max_angle - EXTENSION_THRESHOLD) / (FULL_AMPLITUDE_TARGET - EXTENSION_THRESHOLD))
    timing = max(0, min(30, 30 * (duration - MIN_DURATION) / (IDEAL_DURATION_START - MIN_DURATION), 30 * (MAX_DURATION - duration) / (MAX_DURATION - IDEAL_DURATION_END)))
    tracking = 20 * tracking_ratio
    return dict(amplitude_score=round(amplitude, 2), duration_score=round(timing, 2), tracking_score=round(tracking, 2), total_score=round(amplitude + timing + tracking, 2))
