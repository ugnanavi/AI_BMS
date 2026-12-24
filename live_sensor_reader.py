
import csv
import time
from datetime import datetime

import serial
from serial.tools import list_ports

BAUD_RATE = 115200
CSV_FILE = "live_sensor_data.csv"

print("Available COM ports:")

for port in list_ports.comports():
    print(f"{port.device} - {port.description}")

PORT = input(
    "\nEnter ESP8266 COM port (example COM5): "
).strip()

try:
    with serial.Serial(PORT, BAUD_RATE, timeout=2) as esp:
        time.sleep(2)

        print("\nESP8266 connected!")
        print("Receiving live battery data...")
        print("Press Ctrl+C to stop.\n")

        with open(CSV_FILE, "w", newline="") as file:
            writer = csv.writer(file)

            writer.writerow([
                "timestamp",
                "voltage",
                "current_ma",
                "temperature"
            ])

            while True:
                line = esp.readline().decode(
                    "utf-8", errors="ignore"
                ).strip()

                values = line.split(",")

                if len(values) != 3:
                    continue

                try:
                    voltage, current, temperature = map(
                        float, values
                    )
                except ValueError:
                    continue

                writer.writerow([
                    datetime.now().isoformat(),
                    voltage,
                    current,
                    temperature
                ])

                file.flush()

                print(
                    f"Voltage: {voltage:.3f} V | "
                    f"Current: {current:.2f} mA | "
                    f"Temperature: {temperature:.2f} °C"
                )

except serial.SerialException as error:
    print(f"\nSerial connection error: {error}")

except KeyboardInterrupt:
    print("\nData collection stopped.")
