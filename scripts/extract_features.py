from pathlib import Path
import json

import numpy as np
import pandas as pd

fps_map = {
    "1_Castor_Canada": 10,
    "1_Castor_Canada": 20,
    "2_Castor_Canada": 20,
    "3_Castor_Canada": 20,
    "4_Castor_Canada": 120,
    "AlpineStabilised": 12.5,
    "Arrow_Gopro_Seeded_notStabilised": 5,
    "Arrow_GoPro_Seeded_Stabilised": 5,
    "Arrow_Gopro_UnSeeded_notStabilised": 5,
    "Arrow_GoPro_Unseeded_Stabilised": 5,
    "Arrow_UAS_Seeded_notStabilised": 5,
    "Arrow_UAS_Seeded_Stabilised": 5,
    "Arrow_UAS_Unseeded_notStabilised": 5,
    "Arrow_UAS_Unseeded_Stabilised": 5,
    "Brenta1": 25,
    "BrentaFLIR": 5,
    "LaMorge_orthorectified": 5,
    "LaVence": 30,
    "RiverBradano_NonStabilised": 24,
    "RiverBradano_Stabilised": 24,
    "RiverNoce_12_fps": 12,
    "SalmonRiver_notStabilised": 23.98,
    "StJulien": 25,
    "Thalhofen": 30,
    "Tiber": 6.95}

moving_camera_videos = ("RiverNoce_12_fps",
                        "SalmonRiver_notStabilised",
                        "Arrow_Gopro_Seeded_notStabilised",
                        "Arrow_Gopro_UnSeeded_notStabilised",
                        "Arrow_UAS_Seeded_notStabilised",
                        "Arrow_UAS_Unseeded_notStabilised",
                        "RiverBradano_NonStabilised",
                        "Brenta1",
                        "RiverBradano_Stabilised")
# good videos
# 1_Castor_Canada
# 2_Castor_Canada
# 3_Castor_Canada
# 4_Castor_Canada
# AlpineStabilised
# Arrow_GoPro_Seeded_Stabilised
# Arrow_GoPro_Unseeded_Stabilised
# Arrow_UAS_Seeded_Stabilised
# Arrow_UAS_Unseeded_Stabilised
# LaMorge_orthorectified
# LaVence
# StJulien
# Thalhofen
# Tiber
# BrentaFLIR

def get_time_scale_factor(fps):
    """
    Custom rule for downsampling compensation
    """
    if fps >= 60:
        return 4  
    elif fps >= 20:
        return 2
    else:
        return 1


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


def build_design_matrix(results_dir):
    rows = []

    json_files = sorted(Path(results_dir).glob("*.json"))

    for json_file in json_files:

        video_name = json_file.stem

        print(f"Processing {video_name}")
        if video_name.replace("results_", "") in moving_camera_videos: continue
        with open(json_file, "r") as f:
            video_data = json.load(f)

        for sample_name, sample_data in video_data.items():

            try:
                features = extract_sample_features(sample_data, fps_map[video_name.replace("results_", "")])

                features["video_name"] = video_name
                features["sample_name"] = sample_name

                rows.append(features)

            except Exception as e:
                print(
                    f"Failed: {video_name}/{sample_name}: {e}"
                )

    df = pd.DataFrame(rows)

    cols = (
        ["video_name", "sample_name"]
        + [c for c in df.columns
           if c not in ["video_name", "sample_name"]]
    )

    df = df[cols]

    return df


if __name__ == "__main__":

        RESULTS_DIR = Path("F:\Projects\Water Velocity Estimation\RIVeR\data\json")

        X = build_design_matrix(RESULTS_DIR)

        print("\nDataset shape:")
        print(X.shape)

        print("\nColumns:")
        print(list(X.columns))

        print("\nHead:")
        print(X.head())

        X.to_csv("F:\Projects\Water Velocity Estimation\RIVeR\data\design_matrix.csv", index=False)

        print("\nSaved design_matrix.csv")