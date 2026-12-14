
def calculate_quality_score(
    max_angle,
    duration,
    tracking_ratio
):
    """
    Experimental technical quality score.

    max_angle: maximum knee angle in degrees
    duration: repetition duration in seconds
    tracking_ratio: valid frames / total frames (0 to 1)
    """

    if (
        max_angle is None
        or duration is None
        or tracking_ratio is None
        or duration <= 0
        or not 0 <= tracking_ratio <= 1
    ):
        return None

    # 1. Range of motion: maximum 50 points
    # Provisional target: 165 degrees
    if max_angle >= 165:
        amplitude_score = 50
    elif max_angle >= 145:
        amplitude_score = 35
    else:
        amplitude_score = 15

    # 2. Duration: maximum 30 points
    # Provisional timing ranges
    if 2 <= duration <= 5:
        duration_score = 30
    elif 1 <= duration <= 7:
        duration_score = 20
    else:
        duration_score = 10

    # 3. Tracking: maximum 20 points
    tracking_score = round(
        tracking_ratio * 20, 2
    )

    total_score = round(
        amplitude_score
        + duration_score
        + tracking_score,
        2
    )

    return {
        "amplitude_score": amplitude_score,
        "duration_score": duration_score,
        "tracking_score": tracking_score,
        "total_score": total_score
    }


# Simple test
if __name__ == "__main__":
    result = calculate_quality_score(
        max_angle=170,
        duration=3.0,
        tracking_ratio=0.8
    )

    print("QUALITY SCORE TEST")
    print(result)
