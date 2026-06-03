import cv2
from pathlib import Path
from scripts.utils import sample_step_from_fps, frame_pair_generator

def extract_frame_pairs(video_path: Path, output_path: Path):

    video_name = video_path.stem
    video_out = output_path / video_name
    video_out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = sample_step_from_fps(fps)


    # Save consecutive pairs
    sample_id = 0

    for _, frame1, frame2 in frame_pair_generator(cap, frame_count, step):
    
        sample_dir = video_out / f"sample_{sample_id:04d}"
        print(sample_dir)
        sample_dir.mkdir(parents=True, exist_ok=True)

        frame1_path = sample_dir / "frame_1.jpg"
        frame2_path = sample_dir / "frame_2.jpg"

        cv2.imwrite(str(frame1_path), frame1)
        cv2.imwrite(str(frame2_path), frame2)

        sample_id += 1

    cap.release()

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