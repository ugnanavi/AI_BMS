
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "NASA_DATA"

soc_rows = []
soh_rows = []

BATTERIES = ["B0005", "B0006", "B0007", "B0018"]

def field(obj, name):
    return getattr(obj, name)

for battery in BATTERIES:
    path = DATA_DIR / f"{battery}.mat"

    if not path.exists():
        print("Missing:", path)
        continue

    print("Processing", battery)

    mat = loadmat(
        path,
        squeeze_me=True,
        struct_as_record=False
    )

    cycles = np.atleast_1d(
        field(mat[battery], "cycle")
    )

    reference_capacity = None
    discharge_number = 0

    for cycle in cycles:
        if str(field(cycle, "type")).lower() != "discharge":
            continue

        data = field(cycle, "data")

        if not hasattr(data, "Capacity"):
            continue

        capacity = float(
            np.asarray(field(data, "Capacity")).reshape(-1)[0]
        )

        if not np.isfinite(capacity) or capacity <= 0:
            continue

        discharge_number += 1

        if reference_capacity is None:
            reference_capacity = capacity

        soh = 100 * capacity / reference_capacity

        soh_rows.append({
            "battery_id": battery,
            "cycle": discharge_number,
            "capacity_ah": capacity,
            "reference_capacity_ah": reference_capacity,
            "soh_percent": soh
        })

        time_s = np.asarray(
            field(data, "Time"),
            dtype=float
        ).reshape(-1)

        voltage = np.asarray(
            field(data, "Voltage_measured"),
            dtype=float
        ).reshape(-1)

        current = np.asarray(
            field(data, "Current_measured"),
            dtype=float
        ).reshape(-1)

        temperature = np.asarray(
            field(data, "Temperature_measured"),
            dtype=float
        ).reshape(-1)

        n = min(
            len(time_s),
            len(voltage),
            len(current),
            len(temperature)
        )

        if n < 2:
            continue

        time_s = time_s[:n]
        voltage = voltage[:n]
        current = current[:n]
        temperature = temperature[:n]

        # NASA discharge current is usually negative.
        # Convert discharge magnitude to positive amperes.
        discharge_current = np.maximum(-current, 0)

        dt = np.diff(time_s)
        dt = np.maximum(dt, 0)

        used_ah = np.zeros(n)

        used_ah[1:] = np.cumsum(
            (
                discharge_current[:-1] +
                discharge_current[1:]
            ) / 2 * dt / 3600
        )

        # Approximate SOC assuming the cycle starts full.
        soc = np.clip(
            100 * (1 - used_ah / capacity),
            0,
            100
        )

        for i in range(n):
            if not all(np.isfinite(x) for x in [
                time_s[i],
                voltage[i],
                current[i],
                temperature[i],
                soc[i]
            ]):
                continue

            soc_rows.append({
                "battery_id": battery,
                "cycle": discharge_number,
                "time_s": time_s[i],
                "voltage_v": voltage[i],
                "current_a": current[i],
                "temperature_c": temperature[i],
                "soc_percent": soc[i],
                "soh_percent": soh
            })

soc_df = pd.DataFrame(soc_rows)
soh_df = pd.DataFrame(soh_rows)

if soc_df.empty or soh_df.empty:
    raise RuntimeError(
        "No valid battery records extracted. "
        "Check the NASA_DATA folder and MAT structure."
    )

soc_df.to_csv(BASE / "soc_training.csv", index=False)
soh_df.to_csv(BASE / "soh_training.csv", index=False)

print("\nDATASET PREPARATION COMPLETE!")
print("SOC samples:", len(soc_df))
print("SOH cycles:", len(soh_df))
print("Created soc_training.csv")
print("Created soh_training.csv")
