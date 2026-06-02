fps_map = {
    "1_Castor_Canada": 10,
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



def get_time_scale_factor(fps):

    if fps >= 60:
        return 4

    elif fps >= 20:
        return 2

    else:
        return 1
    

def sample_step_from_fps(fps):

    if fps >= 60:
        return 4

    elif fps >= 20:
        return 2

    else:
        return 1