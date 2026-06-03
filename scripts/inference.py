import cv2
import joblib
import shutil
import tempfile
import numpy as np
from river.core.piv_pipeline import run_analyze_all
from pathlib import Path
import time
from scripts.utils import get_time_scale_factor, sample_step_from_fps
import yaml
from scripts.features import extract_sample_features
import argparse



feature_cols = ['speed_mean', 'speed_std', 'speed_median', 'speed_p10', 'speed_p25', 'speed_p75', 'speed_p90']



def load_model(config):
    return joblib.load(config["paths"]["model_dir"])


def estimate_video_velocity(video_path, model, config):

    video_path = Path(video_path)

    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = sample_step_from_fps(fps)

    print(f"\nVideo: {video_path.name}")
    print(f"FPS : {fps:.2f}")
    print(f"FRAME COUNT: ", frame_count)
    print(f"EFECTIVE FRAME COUNT: ", frame_count//step)
    print(f"Step: {step}")



    frame_ids = []

    for i in range(0, frame_count - step, step + 1):
        frame_ids.extend([i, i + step])

    frames = []
    predictions = []
    frame_idx = 0    
    while True:

        ret, frame = cap.read()
        if not ret: break

        if frame_idx in frame_ids: frames.append(frame)
        if len(frames)==2:

            frame1 = frames[0]
            frame2 = frames[1]
            temp_dir = Path(tempfile.mkdtemp())

            try:
                cv2.imwrite(str(temp_dir / "frame_1.jpg"), frame1)
                cv2.imwrite(str(temp_dir / "frame_2.jpg"), frame2)
                result = run_analyze_all(images_location=temp_dir)
                sample_data = {"shape": result["shape"], "u_median": result["u_median"], "v_median": result["v_median"]}
                features = extract_sample_features(sample_data, fps)
                X = np.array([[features[c] for c in feature_cols]])
                pred = model.predict(X)[0]
                predictions.append(pred)
                print(f"Sample {frame_idx:04d} : "f"{pred:.3f} m/s")

            except Exception as e:
                print(f"Failed sample {frame_idx}: {e}")
            finally:
                shutil.rmtree(temp_dir, ignore_errors=True)


            frames = []
        frame_idx += 1

    cap.release()
    print(f"Frames loaded: {len(frames)}")

    if len(predictions) == 0:
        print("No valid predictions.")
        return None

    predictions = np.array(predictions)

    print("\n" + "=" * 50)
    print("VIDEO RESULT")
    print("=" * 50)

    print(f"Mean velocity   : "f"{predictions.mean():.3f} m/s")
    print(f"Median velocity : "f"{np.median(predictions):.3f} m/s")
    print(f"Std velocity    : "f"{predictions.std():.3f} m/s")

    return predictions.mean()


# =====================================================
# RUN
# =====================================================
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("video_path", type=str, help="Path to the input video")
    args = parser.parse_args()
    video_path = args.video_path

    with open("./data/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    model = load_model(config)

    it = time.time()
    estimate_video_velocity(video_path, model, config)
    et = time.time()
    print("Overall Wasted Time:", et-it)

if __name__ == "__main__":
    main()