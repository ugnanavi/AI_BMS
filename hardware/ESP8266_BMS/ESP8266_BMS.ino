#include <Arduino.h>
#include <Wire.h>
#include <INA226.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <math.h>

// =====================================
// PIN CONNECTIONS
// =====================================
#define INA_SDA D2
#define INA_SCL D1
#define TEMP_PIN D5
#define RED_LED D7
#define BUZZER_PIN D6

// =====================================
// SENSOR OBJECTS
// =====================================
INA226 ina(0x44);

OneWire oneWire(TEMP_PIN);
DallasTemperature tempSensor(&oneWire);

// =====================================
// BATTERY SETTINGS
// =====================================
const float LOAD_RESISTANCE = 100.0;
const float SHUNT_OHMS = 0.1;

// Temperature warning thresholds
const float TEMP_LED_ON = 45.0;
const float TEMP_LED_OFF = 43.0;

// Buzzer disabled until verified safe
const bool BUZZER_GPIO_SAFE = false;

bool inaReady = false;
bool highTempAlert = false;

// =====================================
// SETUP
// =====================================
void setup() {

  Serial.begin(115200);
  delay(1000);

  pinMode(RED_LED, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);

  digitalWrite(RED_LED, LOW);
  digitalWrite(BUZZER_PIN, LOW);

  Wire.begin(INA_SDA, INA_SCL);

  tempSensor.begin();

  inaReady = ina.begin();

  if (inaReady) {
    ina.setMaxCurrentShunt(
      0.2, SHUNT_OHMS
    );
  }
}

// =====================================
// MAIN LOOP
// =====================================
void loop() {

  // -------- TEMPERATURE --------
  tempSensor.requestTemperatures();

  float temperature =
    tempSensor.getTempCByIndex(0);

  bool tempOK =
    temperature != DEVICE_DISCONNECTED_C &&
    isfinite(temperature) &&
    temperature >= -40.0 &&
    temperature <= 125.0;

  // -------- RED LED WARNING --------
  if (!tempOK) {

    // Fail-safe indication for a
    // disconnected temperature sensor
    highTempAlert = true;

  } else if (temperature >= TEMP_LED_ON) {

    highTempAlert = true;

  } else if (temperature <= TEMP_LED_OFF) {

    highTempAlert = false;
  }

  digitalWrite(
    RED_LED,
    highTempAlert ? HIGH : LOW
  );

  // -------- INA226 --------
  bool inaOK =
    inaReady && ina.isConnected();

  float measuredVoltage = NAN;
  float voltage = NAN;
  float currentMA = NAN;

  bool voltageEstimated = false;

  if (inaOK) {

    measuredVoltage =
      ina.getBusVoltage();

    currentMA =
      ina.getCurrent_mA();

    if (isfinite(measuredVoltage) &&
        measuredVoltage >= 2.0 &&
        measuredVoltage <= 4.5) {

      voltage = measuredVoltage;

    } else if (isfinite(currentMA)) {

      // Estimated load voltage:
      // V = I x R
      voltage =
        fabs(currentMA) / 1000.0 *
        LOAD_RESISTANCE;

      voltageEstimated = true;
    }
  }

  // -------- BUZZER --------
  digitalWrite(
    BUZZER_PIN,
    (highTempAlert && BUZZER_GPIO_SAFE)
      ? HIGH : LOW
  );

  // -------- SERIAL OUTPUT --------
  // voltage,current_mA,temperature
  // Compatible with Python CSV reader

  if (inaOK &&
      tempOK &&
      isfinite(voltage) &&
      isfinite(currentMA)) {

    Serial.print(voltage, 3);
    Serial.print(",");

    Serial.print(currentMA, 3);
    Serial.print(",");

    Serial.println(temperature, 2);

  } else {

    Serial.println("SENSOR_ERROR");
  }

  delay(1000);
}
