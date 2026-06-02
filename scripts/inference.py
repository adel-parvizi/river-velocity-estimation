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




with open("./data/config.yaml", "r") as f:
    config = yaml.safe_load(f)
model_dir = config["paths"]["model_dir"]



feature_cols = ['speed_mean', 'speed_std', 'speed_median', 'speed_p10', 'speed_p25', 'speed_p75', 'speed_p90']
model = joblib.load(model_dir)



# =====================================================
# INFERENCE
# =====================================================

def estimate_video_velocity(video_path):

    video_path = Path(video_path)

    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS)

    step = sample_step_from_fps(fps)

    print(f"\nVideo: {video_path.name}")
    print(f"FPS : {fps:.2f}")
    print(f"Step: {step}")

    frames = []

    while True:

        ret, frame = cap.read()
        if not ret:break
        frames.append(frame)

    cap.release()
    print(f"Frames loaded: {len(frames)}")
    predictions = []
    sample_id = 0

    for i in range(0, len(frames) - step, step + 1):

        frame1 = frames[i]
        frame2 = frames[i + step]

        temp_dir = Path(tempfile.mkdtemp())

        try:

            cv2.imwrite(str(temp_dir / "frame_1.jpg"), frame1)
            cv2.imwrite(str(temp_dir / "frame_2.jpg"), frame2)
            result = run_analyze_all(images_location=temp_dir)

            sample_data = {
                "shape": result["shape"],
                "u_median": result["u_median"],
                "v_median": result["v_median"],
            }

            features = extract_sample_features(sample_data, fps)
            X = np.array([[features[c] for c in feature_cols]])
            pred = model.predict(X)[0]
            predictions.append(pred)
            print(f"Sample {sample_id:04d} : "f"{pred:.3f} m/s")
            sample_id += 1

        except Exception as e:

            print(f"Failed sample {sample_id}: {e}")

        finally:

            shutil.rmtree(
                temp_dir,
                ignore_errors=True
            )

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
    
    it = time.time()
    estimate_video_velocity(video_path)
    et = time.time()
    print(et-it)

if __name__ == "__main__":
    main()