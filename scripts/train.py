import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error


# =====================================================
# Load features
# =====================================================

X_df = pd.read_csv("F:\Projects\Water Velocity Estimation\RIVeR\data\design_matrix.csv")

print("Feature matrix shape:")
print(X_df.shape)

# =====================================================
# Load ground truth
# =====================================================

labels = pd.read_excel(
    "F:\Projects\Water Velocity Estimation\RIVeR\data\Validation Numbers.ods",
    engine="odf"
)

labels = labels[["Name", "Real (m/s)"]]

labels.columns = ["video_name", "target"]

print(labels.head())

# =====================================================
# Merge
# =====================================================
X_df["video_name"] = (
    X_df["video_name"]
    .str.replace("^results_", "", regex=True)
)

data = X_df.merge(
    labels,
    on="video_name",
    how="left"
)

print("Merged shape:", data.shape)



MAX_SAMPLES = 25
SEED = 42

balanced_data = (
    data.groupby("video_name", group_keys=False)
      .apply(lambda x: x.sample(n=min(len(x), MAX_SAMPLES), random_state=SEED))
      .reset_index(drop=True)
)

print("Original size:", len(data))
print("Balanced size:", len(data))

print("\nNew distribution:")
print(balanced_data["video_name"].value_counts())


missing = balanced_data["target"].isna().sum()
print("Missing labels:", missing)

if missing > 0:
    print(
        data[balanced_data["target"].isna()][["video_name"]]
        .drop_duplicates()
    )


# =====================================================
# Prepare arrays
# =====================================================

feature_cols = [
    c for c in balanced_data.columns
    if c not in ["video_name", "sample_name", "target"]
]

X = balanced_data[feature_cols].values
y = balanced_data["target"].values

groups = balanced_data["video_name"].values

print("X shape:", X.shape)
print("y shape:", y.shape)

gkf = GroupKFold(n_splits=5)

maes = []
rmses = []

for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    model = RandomForestRegressor(
        n_estimators=300,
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