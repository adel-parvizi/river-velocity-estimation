import numpy as np
from scripts.utils import get_time_scale_factor


def extract_sample_features(sample_data, fps):
    """
    sample_data contains:
    {
        "shape": [H, W],
        "u_median": [...],
        "v_median": [...]
    }
    """

    u = np.array(sample_data["u_median"], dtype=float)
    v = np.array(sample_data["v_median"], dtype=float)

    # ---------------------------------------
    # FIX: temporal normalization
    # ---------------------------------------
    scale = get_time_scale_factor(fps)

    u = u * scale
    v = v * scale

    speed = np.sqrt(u**2 + v**2)

    features = {
        # Speed statistics (NOW PHYSICALLY CONSISTENT)
        "speed_mean": np.nanmean(speed),
        "speed_std": np.nanstd(speed),
        "speed_median": np.nanmedian(speed),
        "speed_min": np.nanmin(speed),
        "speed_max": np.nanmax(speed),

        "speed_p10": np.nanpercentile(speed, 10),
        "speed_p25": np.nanpercentile(speed, 25),
        "speed_p75": np.nanpercentile(speed, 75),
        "speed_p90": np.nanpercentile(speed, 90),

        # U statistics
        "u_mean": np.nanmean(u),
        "u_std": np.nanstd(u),
        "u_min": np.nanmin(u),
        "u_max": np.nanmax(u),

        # V statistics
        "v_mean": np.nanmean(v),
        "v_std": np.nanstd(v),
        "v_min": np.nanmin(v),
        "v_max": np.nanmax(v),

        # NaN ratios
        "u_nan_ratio": np.mean(np.isnan(u)),
        "v_nan_ratio": np.mean(np.isnan(v)),

        # IMPORTANT: keep FPS info
        "fps": fps,
        "scale_factor": scale
    }

    return features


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