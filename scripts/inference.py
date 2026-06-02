import cv2
import joblib
import shutil
import tempfile
import numpy as np
from river.core.piv_pipeline import run_analyze_all
from pathlib import Path

# =====================================================
# SAME TEMPORAL NORMALIZATION AS TRAINING
# =====================================================
from scripts.utils import get_time_scale_factor
def get_time_scale_factor(fps):

    if fps >= 60:
        return 4

    elif fps >= 20:
        return 2

    else:
        return 1


# =====================================================
# SAME STEP LOGIC
# =====================================================

def sample_step_from_fps(fps):

    if fps >= 60:
        return 4

    elif fps >= 20:
        return 2

    else:
        return 1


# =====================================================
# SAME FEATURE EXTRACTION AS TRAINING
# =====================================================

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


# =====================================================
# LOAD MODEL
# =====================================================
feature_cols = ['speed_mean', 'speed_std', 'speed_median', 'speed_p10', 'speed_p25', 'speed_p75', 'speed_p90']
model = joblib.load("F:\\Projects\\Water Velocity Estimation\RIVeR\data\\random_forest_velocity.pkl")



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

        if not ret:
            break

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

            print(
                f"Sample {sample_id:04d} : "
                f"{pred:.3f} m/s"
            )

            sample_id += 1

        except Exception as e:

            print(
                f"Failed sample {sample_id}: {e}"
            )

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

    print(
        f"Mean velocity   : "
        f"{predictions.mean():.3f} m/s"
    )

    print(
        f"Median velocity : "
        f"{np.median(predictions):.3f} m/s"
    )

    print(
        f"Std velocity    : "
        f"{predictions.std():.3f} m/s"
    )

    return predictions.mean()


# =====================================================
# RUN
# =====================================================

video_path = "D:\water_velocity_data\Dataset\Arrow_UAS_Unseeded_Stabilised.avi"
import time
it = time.time()
estimate_video_velocity(video_path)
et = time.time()
print(et-it)