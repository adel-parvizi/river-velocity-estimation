fps_map = {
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


useful_videos = ["1_Castor_Canada",
                 "2_Castor_Canada",
                 "3_Castor_Canada",
                 "4_Castor_Canada",
                 "AlpineStabilised",
                 "Arrow_GoPro_Seeded_Stabilised",
                 "Arrow_GoPro_Unseeded_Stabilised",
                 "Arrow_UAS_Seeded_Stabilised",
                 "Arrow_UAS_Unseeded_Stabilised",
                 "LaMorge_orthorectified",
                 "LaVence",
                 "StJulien",
                 "Thalhofen",
                 "Tiber",
                 "BrentaFLIR"]


def sample_step_from_fps(fps):

    if fps >= 60:
        return 4
    elif fps >= 20:
        return 2
    else:
        return 1


def get_time_scale_factor(fps):
    return sample_step_from_fps(fps)



def frame_pair_generator(cap, frame_count, step):

    frame_ids = set()

    for i in range(0, frame_count - step, step + 1):
        frame_ids.update([i, i + step])

    frames = []
    frame_idx = 0

    while True:

        ret, frame = cap.read()

        if not ret:break

        if frame_idx in frame_ids:
            frames.append(frame)

        if len(frames) == 2:
            yield frame_idx, frames[0], frames[1]
            frames = []

        frame_idx += 1