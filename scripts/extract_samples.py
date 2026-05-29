import cv2
from pathlib import Path


def extract_frame_pairs(video_path: Path, output_root: Path):
    video_name = video_path.stem
    video_out = output_root / video_name
    video_out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    frames = []
    idx = 0

    # Read all frames
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        idx += 1

    cap.release()

    print(f"{video_name}: extracted {len(frames)} frames")

    # Save consecutive pairs
    sample_id = 0

    for i in range(len(frames) - 1):
        sample_dir = video_out / f"sample_{sample_id:04d}"
        sample_dir.mkdir(parents=True, exist_ok=True)

        frame1_path = sample_dir / "frame_1.jpg"
        frame2_path = sample_dir / "frame_2.jpg"

        cv2.imwrite(str(frame1_path), frames[i])
        cv2.imwrite(str(frame2_path), frames[i + 1])

        sample_id += 1


def process_all_videos(input_folder: str, output_folder: str):
    input_folder = Path(input_folder)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    video_extensions = {".mp4", ".avi", ".mov", ".mkv"}

    videos = [v for v in input_folder.iterdir() if v.suffix.lower() in video_extensions]

    for video in videos:
        print(f"Processing {video.name} ...")
        extract_frame_pairs(video, output_folder)


# if __name__ == "__main__":
input_folder = Path("/content/drive/MyDrive/Data")      # <-- your folder with videos
output_folder = Path("/content/Samples")    # <-- output dataset

process_all_videos(input_folder, output_folder)