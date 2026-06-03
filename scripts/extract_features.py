from pathlib import Path
import json
import numpy as np
import pandas as pd
from scripts.utils import fps_map, moving_camera_videos
from scripts.features import extract_sample_features
import yaml
import argparse
import os



with open("./data/config.yaml", "r") as f:
    config = yaml.safe_load(f)

design_matrix_dir = config["paths"]["design_matrix_dir"]
features_dir = config["paths"]["features_dir"]

def build_design_matrix(results_dir, fps_map, moving_camera_videos):
    rows = []
    json_files = sorted(Path(results_dir).glob("*.json"))

    for json_file in json_files:

        video_name = json_file.stem
        print(f"Processing {video_name}")
        if video_name.replace("result_", "") in moving_camera_videos: continue
        with open(json_file, "r") as f:
            video_data = json.load(f)

        for sample_name, sample_data in video_data.items():

            try:
                # print('******************',video_name)
                features = extract_sample_features(sample_data, fps_map[video_name.replace("result_", "")])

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

def main():

    parser = argparse.ArgumentParser(description="Build a design matrix from extracted video features")
    parser.add_argument("--input_dir", type=str, required=True, help="Path to the folder containing JSON feature files")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to save the resulting design_matrix CSV")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_csv = Path(os.path.join(args.output_dir, "design_matrix.csv"))

    df = build_design_matrix(input_dir, fps_map, moving_camera_videos)

    print("\nDataset shape:", df.shape)
    print("\nColumns:", list(df.columns))
    print("\nHead:")
    print(df.head())

    df.to_csv(output_csv, index=False)
    print(f"\nSaved design matrix to {output_csv}")


if __name__ == "__main__":
    main()