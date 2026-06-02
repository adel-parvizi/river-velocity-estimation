import numpy as np
from scripts.utils import get_time_scale_factor


def extract_sample_features(sample_data, fps):

    u = np.array(sample_data["u_median"], dtype=float)
    v = np.array(sample_data["v_median"], dtype=float)

    scale = get_time_scale_factor(fps)

    u = u * scale
    v = v * scale

    speed = np.sqrt(u**2 + v**2)

    features = {

        # speed
        "speed_mean": np.nanmean(speed),
        "speed_std": np.nanstd(speed),
        "speed_median": np.nanmedian(speed),
        "speed_min": np.nanmin(speed),
        "speed_max": np.nanmax(speed),

        "speed_p10": np.nanpercentile(speed, 10),
        "speed_p25": np.nanpercentile(speed, 25),
        "speed_p75": np.nanpercentile(speed, 75),
        "speed_p90": np.nanpercentile(speed, 90),

    }

    return features