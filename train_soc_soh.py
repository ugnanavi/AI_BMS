
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    r2_score
)

BASE = Path(__file__).resolve().parent

# =====================================
# 1. TRAIN SOC MODEL
# =====================================

print("\nTraining SOC model...")

soc = pd.read_csv(BASE / "soc_training.csv")

features_soc = [
    "voltage_v",
    "current_a",
    "temperature_c"
]

soc = soc.dropna(
    subset=features_soc + ["soc_percent", "battery_id"]
)

# Hold out one complete battery for testing
train_soc = soc[soc["battery_id"] != "B0018"]
test_soc = soc[soc["battery_id"] == "B0018"]

if train_soc.empty or test_soc.empty:
    raise ValueError("SOC train/test data is missing.")

soc_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=18,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

soc_model.fit(
    train_soc[features_soc],
    train_soc["soc_percent"]
)

soc_pred = soc_model.predict(
    test_soc[features_soc]
)

soc_mae = mean_absolute_error(
    test_soc["soc_percent"],
    soc_pred
)

soc_r2 = r2_score(
    test_soc["soc_percent"],
    soc_pred
)

joblib.dump(
    soc_model,
    BASE / "soc_model.pkl"
)

print("SOC model trained!")
print(f"SOC MAE: {soc_mae:.2f}%")
print(f"SOC R2: {soc_r2:.3f}")

# =====================================
# FIGURE 5.3: ACTUAL VS PREDICTED SOC
# =====================================

actual_soc = test_soc["soc_percent"].to_numpy()
predicted_soc = soc_pred

# Arrange both arrays by actual SOC for a
# clearer comparison of model predictions.
order = np.argsort(actual_soc)

actual_sorted = actual_soc[order]
predicted_sorted = predicted_soc[order]

plt.figure(figsize=(10, 5))

plt.plot(
    actual_sorted,
    label="Actual SOC",
    color="blue",
    linewidth=2
)

plt.plot(
    predicted_sorted,
    label="Predicted SOC (Random Forest)",
    color="orange",
    linewidth=1.5,
    alpha=0.85
)

plt.xlabel("Test Samples Ordered by Actual SOC")
plt.ylabel("State of Charge (SOC %)")
plt.title(
    "Actual vs Predicted SOC Using Random Forest Regression"
)

plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.ylim(0, 105)

plt.text(
    0.02,
    0.95,
    f"MAE = {soc_mae:.2f} percentage points\n"
    f"R² = {soc_r2:.3f}",
    transform=plt.gca().transAxes,
    verticalalignment="top",
    bbox=dict(
        facecolor="white",
        edgecolor="gray",
        alpha=0.9
    )
)

plt.tight_layout()

plt.savefig(
    BASE / "SOC_Actual_vs_Predicted.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("SOC comparison graph saved successfully!")


# =====================================
# 2. TRAIN SOH MODEL
# =====================================

print("\nTraining SOH model...")

soh = pd.read_csv(BASE / "soh_training.csv")

features_soh = ["cycle"]

soh = soh.dropna(
    subset=features_soh + ["soh_percent", "battery_id"]
)

train_soh = soh[soh["battery_id"] != "B0018"]
test_soh = soh[soh["battery_id"] == "B0018"]

if train_soh.empty or test_soh.empty:
    raise ValueError("SOH train/test data is missing.")

soh_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

soh_model.fit(
    train_soh[features_soh],
    train_soh["soh_percent"]
)

soh_pred = soh_model.predict(
    test_soh[features_soh]
)

soh_mae = mean_absolute_error(
    test_soh["soh_percent"],
    soh_pred
)

soh_r2 = r2_score(
    test_soh["soh_percent"],
    soh_pred
)

joblib.dump(
    soh_model,
    BASE / "soh_model.pkl"
)

print("SOH model trained!")
print(f"SOH MAE: {soh_mae:.2f}%")
print(f"SOH R2: {soh_r2:.3f}")

# ==========================================
# FIGURE 5.4: SOH PREDICTION AND BATTERY AGING
# ==========================================

import matplotlib.pyplot as plt

# Get actual SOH, predicted SOH and cycle number
cycles = test_soh["cycle"].to_numpy()
actual_soh = test_soh["soh_percent"].to_numpy()
predicted_soh = soh_pred

# Sort all values by battery cycle number
order = np.argsort(cycles)

cycles = cycles[order]
actual_soh = actual_soh[order]
predicted_soh = predicted_soh[order]

# Create the graph
plt.figure(figsize=(10, 5))

plt.plot(
    cycles,
    actual_soh,
    label="Actual SOH (NASA Dataset)",
    color="blue",
    linewidth=2,
    marker="o",
    markersize=3
)

plt.plot(
    cycles,
    predicted_soh,
    label="Predicted SOH (Random Forest)",
    color="orange",
    linewidth=2,
    linestyle="--"
)

plt.xlabel("Battery Cycle Number")
plt.ylabel("State of Health (SOH %)")
plt.title(
    "SOH Prediction and Battery Aging Analysis"
)

plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)

plt.text(
    0.02,
    0.05,
    f"MAE = {soh_mae:.2f} percentage points\n"
    f"R² = {soh_r2:.3f}",
    transform=plt.gca().transAxes,
    fontsize=10,
    bbox=dict(
        facecolor="white",
        edgecolor="gray",
        alpha=0.9
    )
)

plt.tight_layout()

# Save high-quality graph
plt.savefig(
    BASE / "SOH_Prediction_Battery_Aging.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("SOH aging graph saved successfully!")


print("\n================================")
print("AI TRAINING COMPLETED!")
print("Created soc_model.pkl")
print("Created soh_model.pkl")
print("================================")
