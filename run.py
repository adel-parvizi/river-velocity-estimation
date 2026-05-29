from pathlib import Path
from river.core.piv_pipeline import run_analyze_all  # adjust import

if __name__ == "__main__":
    images_path = Path(r"F:\Projects\Water Velocity Estimation\RIVeR\examples\data\frames\canuelas")

    result = run_analyze_all(
        images_location=images_path
    )

    print("Done!")
    print(result["shape"])
    print(len(result["u_median"]))