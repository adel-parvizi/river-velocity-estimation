from pathlib import Path

from scripts.extract_samples import process_all_videos
from scripts.process_samples import process_all_samples


VIDEOS_DIR = Path("D:\\water_velocity_data\Dataset")
SAMPLES_DIR = Path("D:\\water_velocity_data\Dataset\Samples")
RESULTS_DIR = Path("D:\\water_velocity_data\Dataset\Results")


def main():

    # STEP 1: extract frame-pair samples
    process_all_videos(
        input_root=VIDEOS_DIR,
        output_root=SAMPLES_DIR,
    )

    # STEP 2: run PIV processing for every video
    RESULTS_DIR.mkdir(exist_ok=True)

    for video_folder in SAMPLES_DIR.iterdir():
        print(str(SAMPLES_DIR))
        if not video_folder.is_dir():
            continue

        print(f"\nProcessing {video_folder.name} ...")

        output_file = RESULTS_DIR / f"{video_folder.name}.json"

        process_all_samples(
            video_folder=video_folder,
            output_file=output_file,
        )

    print("\nPipeline completed!")


if __name__ == "__main__":
    main()