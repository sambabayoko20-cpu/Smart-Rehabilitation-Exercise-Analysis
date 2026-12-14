"""Q3-D1 experimental scoring for completed knee extensions, pre-calibration."""
from dataclasses import dataclass
import math

SCORE_VERSION = 'V5.0-precalibration'
EXTENSION_THRESHOLD = 165.0

@dataclass(frozen=True)
class ScoreConfig:
    angle_low: float = 150.0
    angle_target: float = 175.0
    duration_low: float = 0.5
    duration_ideal_start: float = 2.5
    duration_ideal_end: float = 4.0
    duration_high: float = 7.0

    def __post_init__(self):
        values = (self.angle_low, self.angle_target, self.duration_low,
                  self.duration_ideal_start, self.duration_ideal_end, self.duration_high)
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Configuration must be finite')
        if not 0 <= self.angle_low < self.angle_target <= 180:
            raise ValueError('Invalid angle range')
        if not 0 <= self.duration_low < self.duration_ideal_start <= self.duration_ideal_end < self.duration_high:
            raise ValueError('Invalid duration range')

DEFAULT_CONFIG = ScoreConfig()

def clamp(value):
    return max(0.0, min(1.0, value))

def calculate_quality_score(max_angle, duration, tracking_ratio, config=DEFAULT_CONFIG):
    """Return scores for a completed repetition, or None for invalid input.

    Tracking validity is not anatomical accuracy. No clinical interpretation.
    The caller must establish completion using the state machine.
    """
    if any(v is None or not math.isfinite(v) for v in (max_angle, duration, tracking_ratio)):
        return None
    if not EXTENSION_THRESHOLD <= max_angle <= 180 or duration <= 0 or not 0 <= tracking_ratio <= 1:
        return None
    a = 10 * clamp((max_angle-config.angle_low)/(config.angle_target-config.angle_low))
    d = 45 * clamp(min((duration-config.duration_low)/(config.duration_ideal_start-config.duration_low),
                       (config.duration_high-duration)/(config.duration_high-config.duration_ideal_end)))
    r = 45 * tracking_ratio
    return dict(amplitude_score=round(a, 2), duration_score=round(d, 2),
                tracking_score=round(r, 2), total_score=round(a+d+r, 2),
                movement_quality_score=round(100*(a+d)/55, 2),
                tracking_validity_percent=round(100*tracking_ratio, 2),
                score_version=SCORE_VERSION)

if __name__ == '__main__':
    print(SCORE_VERSION)
    print(calculate_quality_score(174, 2.3, 1.0))
