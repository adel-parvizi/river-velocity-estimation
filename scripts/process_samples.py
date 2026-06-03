from pathlib import Path
import json
from river.core.piv_pipeline import run_analyze_all
import argparse
import os

def process_all_samples(video_folder: Path, output_file: Path):
    all_results = {}

    sample_folders = sorted([
        p for p in video_folder.iterdir()
        if p.is_dir() and p.name.startswith("sample_")
    ])

    print(f"Found {len(sample_folders)} samples")

    for i, sample_path in enumerate(sample_folders):
        print(f"Processing {sample_path.name} ({i+1}/{len(sample_folders)})")

        try:
            result = run_analyze_all(images_location=sample_path)

            all_results[sample_path.name] = {
                "shape": result["shape"],
                "u_median": result["u_median"],
                "v_median": result["v_median"],
            }

        except Exception as e:
            print(f"Failed on {sample_path.name}: {e}")

    # Save everything
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        json.dump(all_results, f)

    print(f"Saved results to {output_file}")


def main():

    parser = argparse.ArgumentParser(description="Run PIV analysis on extracted samples")
    parser.add_argument("--input_dir", type=str, required=True, help="Path to folder containing sample_* directories")
    parser.add_argument("--output_file", type=str, required=True, help="Path to save JSON results")

    args = parser.parse_args()
    for vid in os.listdir(args.input_dir):
        process_all_samples(Path(os.path.join(args.input_dir, vid)), Path(os.path.join(args.output_file, f"result_{vid}.json")))


if __name__ == "__main__":
    main()