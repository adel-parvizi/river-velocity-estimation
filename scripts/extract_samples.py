import cv2
from pathlib import Path


def extract_frame_pairs(video_path: Path, output_path: Path):

    video_name = video_path.stem
    video_out = output_path / video_name
    video_out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS)
    # YOUR
    if fps >= 60:
        step = 4
    elif fps >= 20:
        step = 2
    else:
        step = 1
    frames = []
    idx = 0

    # Read all frames
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        idx += 1
        print(len(frames))

    cap.release()

    print(f"{video_name}: extracted {len(frames)} frames")

    # Save consecutive pairs
    sample_id = 0

    for i in range(0, len(frames) - step, step):
        sample_dir = video_out / f"sample_{sample_id:04d}"
        print(sample_dir)
        sample_dir.mkdir(parents=True, exist_ok=True)

        frame1_path = sample_dir / "frame_1.jpg"
        frame2_path = sample_dir / "frame_2.jpg"

        cv2.imwrite(str(frame1_path), frames[i])
        cv2.imwrite(str(frame2_path), frames[i + step])

        sample_id += 1


def process_all_videos(input_root: str, output_root: str):
    input_folder = Path(input_root)
    output_folder = Path(output_root)
    output_folder.mkdir(parents=True, exist_ok=True)

    video_extensions = {".mp4", ".avi", ".mov", ".mkv"}

    videos = [v for v in input_folder.iterdir() if v.suffix.lower() in video_extensions]
    #print(videos)
    for video in videos:
        print(f"Processing {video.name} ...")
        extract_frame_pairs(video, output_folder)