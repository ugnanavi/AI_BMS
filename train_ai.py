
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "battery_training.csv"
MODEL_PATH = BASE / "battery_temp_model.pkl"

# Dataset must contain:
# time_s, voltage_v, current_a, temperature_c
if not DATA_PATH.exists():
    print("Missing battery_training.csv")
    print("Please obtain a real battery dataset first.")
    raise SystemExit(1)

df = pd.read_csv(DATA_PATH)

required = [
    "time_s",
    "voltage_v",
    "current_a",
    "temperature_c"
]

if not all(col in df.columns for col in required):
    raise ValueError(
        "Dataset needs columns: " + ", ".join(required)
    )

df = df[required].copy()

for col in required:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna().sort_values("time_s")

# This simple implementation assumes:
# one continuous experiment, sampled every 2 seconds.
# Predict temperature 10 minutes later.
SAMPLE_SECONDS = 2
PREDICTION_SECONDS = 600
STEPS_AHEAD = PREDICTION_SECONDS // SAMPLE_SECONDS

if len(df) < STEPS_AHEAD + 200:
    raise ValueError(
        "Not enough data for a 10-minute forecast."
    )

df["target_temp"] = df["temperature_c"].shift(
    -STEPS_AHEAD
)

df = df.dropna()

features = [
    "voltage_v",
    "current_a",
    "temperature_c"
]

X = df[features]
y = df["target_temp"]

# Time-ordered split avoids random future-to-past leakage.
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]
y_train = y.iloc[:split]
y_test = y.iloc[split:]

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    min_samples_leaf=3,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

joblib.dump(model, MODEL_PATH)

print("AI model trained successfully!")
print(f"Mean Absolute Error: {mae:.3f} °C")
print(f"R2 Score: {r2:.3f}")
print(f"Saved model: {MODEL_PATH}")
