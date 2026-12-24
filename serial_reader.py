
import serial
import json
import csv
import os
import time
from datetime import datetime

PORT = "COM3"
BAUD_RATE = 115200
CSV_FILE = "sensor_data.csv"

fields = [
    "timestamp",
    "temperature",
    "bus_voltage",
    "shunt_mv",
    "ina_ok",
    "temp_ok"
]

# Create CSV header if needed
if not os.path.exists(CSV_FILE) or os.path.getsize(CSV_FILE) == 0:
    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

print("Connecting to ESP8266 on", PORT)

try:
    with serial.Serial(PORT, BAUD_RATE, timeout=3) as esp:
        time.sleep(2)
        esp.reset_input_buffer()

        print("Connected! Waiting for sensor readings...")
        print("Press Ctrl+C to stop.")

        while True:
            line = esp.readline().decode(
                "utf-8", errors="replace"
            ).strip()

            if not line.startswith("{"):
                if line:
                    print("Device:", line)
                continue

            try:
                reading = json.loads(line)

                row = {
                    "timestamp": datetime.now().isoformat(
                        timespec="seconds"
                    ),
                    "temperature": reading.get("temperature"),
                    "bus_voltage": reading.get("bus_voltage"),
                    "shunt_mv": reading.get("shunt_mv"),
                    "ina_ok": reading.get("ina_ok"),
                    "temp_ok": reading.get("temp_ok")
                }

                with open(CSV_FILE, "a", newline="") as f:
                    writer = csv.DictWriter(
                        f, fieldnames=fields
                    )
                    writer.writerow(row)

                print(
                    "Temperature:", row["temperature"],
                    "°C | Bus voltage:", row["bus_voltage"],
                    "V | Shunt:", row["shunt_mv"], "mV"
                )

            except (json.JSONDecodeError, ValueError):
                print("Skipped invalid data:", line)

except serial.SerialException as error:
    print("Serial connection error:", error)
    print("Check COM3 and close Arduino Serial Monitor.")

except KeyboardInterrupt:
    print("\nSensor logging stopped.")
