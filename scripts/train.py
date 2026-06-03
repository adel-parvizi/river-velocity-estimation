import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error
import yaml
import joblib
import time

def main():

    parser = argparse.ArgumentParser(description="Train a RandomForest model on the water velocity dataset")

    parser.add_argument(
        "--config",
        type=str,
        default="./data/config.yaml",
        help="Path to the YAML configuration file (default: ./data/config.yaml)"
    )

    parser.add_argument(
        "--design_matrix",
        type=str,
        default=None,
        help="Optional path to the design matrix CSV. If not provided, the path from the config will be used."
    )

    parser.add_argument(
        "--model_output",
        type=str,
        default=None,
        help="Optional path to save the trained model. If not provided, the path from the config will be used."
    )
    args = parser.parse_args()


    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    design_matrix_dir = args.design_matrix or config["paths"]["design_matrix_dir"]
    label_dir =config["paths"]["label_dir"]

    estimators_number =config["constants"]["estimators_number"]
    max_samples = config["constants"]["max_samples"]

    X_df = pd.read_csv(design_matrix_dir)
    print("Feature matrix shape:")
    print(X_df.shape)


    labels = pd.read_excel(label_dir,engine="odf")
    labels = labels[["Name", "Real (m/s)"]]
    labels.columns = ["video_name", "target"]
    print(labels.head())


    X_df["video_name"] = (X_df["video_name"].str.replace("^results_", "", regex=True))
    data = X_df.merge(labels, on="video_name", how="left")
    print("Merged shape:", data.shape)



    SEED = 42

    balanced_data = (
        data.groupby("video_name", group_keys=False)
        .apply(lambda x: x.sample(n=min(len(x), max_samples), random_state=SEED))
        .reset_index(drop=True)
    )

    print("Original size:", len(data))
    print("Balanced size:", len(data))

    print("\nNew distribution:")
    print(balanced_data["video_name"].value_counts())


    missing = balanced_data["target"].isna().sum()
    print("Missing labels:", missing)

    if missing > 0:
        print(data[balanced_data["target"].isna()][["video_name"]].drop_duplicates())


    feature_cols = [c for c in balanced_data.columns if c not in ["video_name", "sample_name", "target"]]

    X = balanced_data[feature_cols].values
    y = balanced_data["target"].values
    groups = balanced_data["video_name"].values

    print("X shape:", X.shape)
    print("y shape:", y.shape)

    gkf = GroupKFold(n_splits=5)

    maes = []
    rmses = []

    start_time = time.time()
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = RandomForestRegressor(
            n_estimators=estimators_number,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))

        maes.append(mae)
        rmses.append(rmse)

        print(f"Fold {fold+1}: MAE={mae:.4f}, RMSE={rmse:.4f}")
    
    # -------------------------
    # Final report
    # -------------------------
    print("\n===================================")
    print("CROSS VALIDATION RESULT")
    print("===================================")
    print(f"MAE  : {np.mean(maes):.4f} ± {np.std(maes):.4f}")
    print(f"RMSE : {np.mean(rmses):.4f} ± {np.std(rmses):.4f}")

    # -------------------------
    # Train final model
    # -------------------------
    final_model = RandomForestRegressor(
        n_estimators=estimators_number,
        random_state=42,
        n_jobs=-1
    )

    final_model.fit(X, y)

    # -------------------------
    # Save model
    # -------------------------
    model_path = args.model_output or config["paths"]["model_dir"]
    joblib.dump(final_model, model_path)

    print(f"\nModel saved to: {model_path}")
    print(f"Total runtime: {time.time() - start_time:.2f} seconds")

if __name__ == "__main__":
    main()