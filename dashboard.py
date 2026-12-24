
from pathlib import Path
from datetime import datetime
import csv
import html
import math

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# =========================================================
# AI-BASED PREDICTIVE BATTERY MANAGEMENT SYSTEM
# COMPLETE DASHBOARD - NASA + LIVE HARDWARE
# =========================================================

BASE = Path(__file__).resolve().parent

DATASET_FILE = BASE / "soc_training.csv"
SOC_FILE = BASE / "soc_model.pkl"
SOH_FILE = BASE / "soh_model.pkl"
LIVE_FILE = BASE / "live_sensor_data.csv"
OLD_SENSOR_FILE = BASE / "sensor_data.csv"
FAULT_FILE = BASE / "fault_history.csv"

st.set_page_config(
    page_title="AI Predictive EV BMS",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# DASHBOARD DESIGN
# =========================================================

st.markdown("""
<style>
.stApp {
    background: #081525;
    color: #ffffff;
}
.block-container {
    max-width: 1500px;
    padding-top: 1.5rem;
}
[data-testid="stSidebar"] {
    background: #10233c;
}
.stApp h1, .stApp h2, .stApp h3,
.stApp h4, .stApp p, .stApp label {
    color: #ffffff;
}
[data-testid="stMetric"] {
    background: #192f4d;
    border: 1px solid #496e97;
    border-radius: 14px;
    padding: 16px;
}
[data-testid="stMetricLabel"] *,
[data-testid="stMetricValue"] *,
[data-testid="stMetricDelta"] * {
    color: #ffffff !important;
}
[data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] p,
[data-testid="stRadio"] label p {
    color: #ffffff !important;
}
[data-baseweb="select"] > div {
    background: #ffffff !important;
}
[data-baseweb="select"] span,
[data-baseweb="select"] input {
    color: #15243a !important;
    -webkit-text-fill-color: #15243a !important;
}
[data-baseweb="select"] svg {
    fill: #15243a !important;
}
[role="listbox"], [role="option"] {
    background: #ffffff !important;
    color: #15243a !important;
}
.stButton button {
    background: #237fd4;
    color: white !important;
    border-radius: 9px;
    font-weight: 700;
}
.stButton button:hover {
    background: #3498ef;
    color: white !important;
}
[data-testid="stCaptionContainer"] p {
    color: #c5d7ee !important;
}
.hero {
    background: linear-gradient(110deg,#174674,#10243e);
    border: 1px solid #4678a7;
    border-radius: 18px;
    padding: 25px;
    margin-bottom: 20px;
}
.hero h1 {
    color: white !important;
    margin: 0;
}
.hero p {
    color: #dcecff !important;
}
.bms-card {
    background: #192f4d;
    border: 1px solid #496e97;
    border-radius: 15px;
    padding: 20px;
    min-height: 130px;
    margin-bottom: 12px;
}
.bms-label {
    color: #d9e9ff;
    font-size: 14px;
    font-weight: 600;
}
.bms-value {
    color: white;
    font-size: 27px;
    font-weight: 800;
    margin-top: 10px;
    overflow-wrap: anywhere;
}
.bms-note {
    color: #c3dbf6;
    font-size: 12px;
    margin-top: 8px;
}
.bms-message {
    background: #173653;
    border: 1px solid #5a88b5;
    border-left: 5px solid #57adff;
    border-radius: 12px;
    padding: 15px;
    margin: 12px 0;
}
.bms-message * {
    color: white !important;
}
.bms-message.good {
    background: #123e39;
    border-color: #35c9a5;
}
.bms-message.warn {
    background: #49351b;
    border-color: #e0a74b;
}
.bms-message.danger {
    background: #4b202b;
    border-color: #ed7185;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# DISPLAY HELPERS
# =========================================================

def safe(value):
    return html.escape(str(value))


def card(label, value, note=""):
    st.markdown(f"""
    <div class="bms-card">
      <div class="bms-label">{safe(label)}</div>
      <div class="bms-value">{safe(value)}</div>
      <div class="bms-note">{safe(note)}</div>
    </div>
    """, unsafe_allow_html=True)


def message(title, detail="", kind="neutral"):
    if kind not in ("neutral", "good", "warn", "danger"):
        kind = "neutral"

    st.markdown(f"""
    <div class="bms-message {kind}">
      <strong>{safe(title)}</strong>
      <p>{safe(detail)}</p>
    </div>
    """, unsafe_allow_html=True)


def plot_line(df, x, y, title, color="#55adff",
              y_range=None):
    if df.empty:
        st.info("Waiting for graph data.")
        return

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df[x],
        y=df[y],
        mode="lines+markers",
        line=dict(color=color, width=3),
        marker=dict(size=4),
        name=title
    ))

    fig.update_layout(
        title=title,
        paper_bgcolor="#192f4d",
        plot_bgcolor="#192f4d",
        font=dict(color="white"),
        height=320,
        margin=dict(l=35, r=20, t=55, b=40),
        xaxis=dict(gridcolor="#355270"),
        yaxis=dict(
            gridcolor="#355270",
            range=y_range
        ),
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)


def progress_value(value):
    return int(max(0, min(100, value)))


# =========================================================
# LOAD TRAINED AI MODELS
# =========================================================

@st.cache_resource
def load_models():
    # Load only locally trained, trusted model files.
    soc = joblib.load(SOC_FILE)
    soh = joblib.load(SOH_FILE)
    return soc, soh


@st.cache_data
def load_nasa_dataset():
    return pd.read_csv(DATASET_FILE)


def get_soc_model():
    if not SOC_FILE.exists():
        raise FileNotFoundError("soc_model.pkl not found")
    return load_models()[0]


def predict_soc(voltage, current_a, temperature):
    model = get_soc_model()

    features = pd.DataFrame([{
        "voltage_v": float(voltage),
        "current_a": float(current_a),
        "temperature_c": float(temperature)
    }])

    value = float(model.predict(features)[0])

    if not math.isfinite(value):
        raise ValueError("Invalid SOC prediction")

    return max(0.0, min(100.0, value))


def predict_soh(cycle):
    if not SOH_FILE.exists():
        raise FileNotFoundError("soh_model.pkl not found")

    model = load_models()[1]

    features = pd.DataFrame([{
        "cycle": int(cycle)
    }])

    value = float(model.predict(features)[0])

    if not math.isfinite(value):
        raise ValueError("Invalid SOH prediction")

    return max(0.0, min(120.0, value))


def battery_health(soh):
    if soh < 80:
        return "SERVICE REVIEW"
    if soh < 90:
        return "AGING BATTERY"
    return "GOOD HEALTH"


# =========================================================
# FAULT DETECTION
# Educational demonstration thresholds only
# =========================================================

def detect_fault(voltage, current_a, temperature,
                 sensor_ok=True):
    try:
        values = [
            float(voltage),
            float(current_a),
            float(temperature)
        ]
        if not all(math.isfinite(v) for v in values):
            sensor_ok = False
    except (ValueError, TypeError):
        sensor_ok = False

    if not sensor_ok:
        return {
            "level": "SENSOR FAULT",
            "fault": "Invalid or missing sensor readings",
            "led": "RED",
            "buzzer": "ON",
            "cutoff": "REVIEW REQUIRED"
        }

    critical = []
    warning = []

    if voltage <= 2.80:
        critical.append("Critical undervoltage")
    elif voltage <= 3.20:
        warning.append("Low voltage")

    if voltage >= 4.30:
        critical.append("Critical overvoltage")
    elif voltage >= 4.15:
        warning.append("High voltage")

    if temperature >= 60:
        critical.append("Critical temperature")
    elif temperature >= 45:
        warning.append("High temperature")

    if abs(current_a) >= 3.0:
        critical.append("Critical current")
    elif abs(current_a) >= 2.0:
        warning.append("High current")

    if critical:
        return {
            "level": "CRITICAL",
            "fault": ", ".join(critical),
            "led": "RED",
            "buzzer": "ON",
            "cutoff": "REQUESTED - SIMULATION"
        }

    if warning:
        return {
            "level": "WARNING",
            "fault": ", ".join(warning),
            "led": "YELLOW",
            "buzzer": "INTERMITTENT",
            "cutoff": "NOT REQUESTED"
        }

    return {
        "level": "NORMAL",
        "fault": "No abnormal condition",
        "led": "GREEN",
        "buzzer": "OFF",
        "cutoff": "NOT REQUESTED"
    }


def show_fault(result):
    level = result["level"]

    kind = (
        "good" if level == "NORMAL"
        else "warn" if level == "WARNING"
        else "danger"
    )

    message(
        level,
        result["fault"],
        kind
    )

    a, b, c = st.columns(3)

    with a:
        card(
            "WARNING INDICATOR",
            result["led"],
            "Dashboard indicator"
        )
    with b:
        card(
            "BUZZER STATUS",
            result["buzzer"],
            "Requested warning state"
        )
    with c:
        card(
            "LOAD CUTOFF",
            result["cutoff"],
            "No physical cutoff hardware"
        )


def save_fault(result, voltage, current, temperature):
    fields = [
        "timestamp",
        "fault_level",
        "fault_type",
        "voltage_v",
        "current_a",
        "temperature_c",
        "led_status",
        "buzzer_status",
        "cutoff_status"
    ]

    record = {
        "timestamp": datetime.now().isoformat(
            timespec="seconds"
        ),
        "fault_level": result["level"],
        "fault_type": result["fault"],
        "voltage_v": voltage,
        "current_a": current,
        "temperature_c": temperature,
        "led_status": result["led"],
        "buzzer_status": result["buzzer"],
        "cutoff_status": result["cutoff"]
    }

    new_file = (
        not FAULT_FILE.exists()
        or FAULT_FILE.stat().st_size == 0
    )

    with open(
        FAULT_FILE, "a", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)

        if new_file:
            writer.writeheader()

        writer.writerow(record)


# =========================================================
# LIVE HARDWARE DATA READER
# =========================================================

def read_live_data():
    if not LIVE_FILE.exists():
        return None, "live_sensor_data.csv not found"

    try:
        # Read afresh because Python is continuously
        # appending sensor readings to this file.
        df = pd.read_csv(LIVE_FILE)

        required = [
            "timestamp",
            "voltage",
            "current_ma",
            "temperature"
        ]

        missing = [
            col for col in required
            if col not in df.columns
        ]

        if missing:
            return None, (
                "Missing CSV columns: " + ", ".join(missing)
            )

        if df.empty:
            return None, "Waiting for ESP8266 readings"

        df["timestamp"] = pd.to_datetime(
            df["timestamp"], errors="coerce"
        )

        for col in required[1:]:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )

        df = df.dropna(subset=required).copy()

        df = df[
            np.isfinite(df["voltage"])
            & np.isfinite(df["current_ma"])
            & np.isfinite(df["temperature"])
        ]

        if df.empty:
            return None, "No valid sensor readings"

        df = df.sort_values("timestamp").tail(500)

        # ESP8266 sends current in milliamps.
        # AI model expects current in amperes.
        df["current_a"] = df["current_ma"] / 1000.0

        return df.reset_index(drop=True), None

    except Exception as exc:
        return None, str(exc)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.title("⚡ AI EV BMS")
    st.caption("Predictive Battery Intelligence")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Live Hardware + AI",
            "Live AI Simulation",
            "Fault & Emergency Response",
            "Battery Aging Analysis",
            "Dataset Explorer",
            "Hardware Sensors",
            "Model Performance"
        ]
    )

    st.divider()

    st.markdown("**Hardware:** ESP8266 NodeMCU")
    st.markdown("**Voltage/Current:** INA226")
    st.markdown("**Temperature:** DS18B20")
    st.markdown("**AI:** Python Random Forest")

    st.caption(
        "Educational BMS prototype. "
        "Physical battery protection is independent "
        "of this dashboard."
    )


st.markdown("""
<div class="hero">
  <h1>🔋 AI Predictive Battery Management System</h1>
  <p>
    Real-Time Hardware Monitoring |
    AI SOC Prediction |
    NASA Battery Simulation |
    SOH Aging Analysis |
    Intelligent Fault Detection
  </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# PAGE 1 - LIVE HARDWARE + AI
# =========================================================

if page == "Live Hardware + AI":

    st.subheader("📡 Real-Time Battery Monitoring")

    message(
        "LIVE HARDWARE MODE",
        "Measurements are collected from ESP8266 "
        "through USB serial and saved to CSV.",
        "neutral"
    )

    st.caption(
        "Keep live_sensor_reader.py running in "
        "a separate terminal."
    )

    @st.fragment(run_every="2s")
    def live_panel():

        df, error = read_live_data()

        if error:
            message("HARDWARE DATA ERROR", error, "danger")
            return

        latest = df.iloc[-1]

        voltage = float(latest["voltage"])
        current_ma = float(latest["current_ma"])
        current_a = float(latest["current_a"])
        temperature = float(latest["temperature"])

        last_time = latest["timestamp"].to_pydatetime()
        age = (datetime.now() - last_time).total_seconds()

        is_live = -5 <= age <= 10

        if is_live:
            message(
                "ESP8266 CONNECTED",
                "Live sensor data is updating.",
                "good"
            )
        else:
            message(
                "SENSOR DATA STALE",
                "The latest CSV reading is old. "
                "Check your ESP8266 and Python reader.",
                "warn"
            )

        st.caption(
            f"Last sensor reading: {last_time} | "
            f"Data age: {age:.1f} seconds"
        )

        st.subheader("⚡ Live Battery Measurements")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            card(
                "BATTERY VOLTAGE",
                f"{voltage:.3f} V",
                "INA226 bus voltage"
            )

        with c2:
            card(
                "BATTERY CURRENT",
                f"{current_ma:.2f} mA",
                "INA226 measured current"
            )

        with c3:
            card(
                "BATTERY TEMPERATURE",
                f"{temperature:.2f} °C",
                "DS18B20 sensor"
            )

        with c4:
            card(
                "COMMUNICATION",
                "LIVE" if is_live else "STALE",
                "ESP8266 USB serial"
            )

        # -----------------------------------------
        # AI SOC PREDICTION
        # -----------------------------------------

        st.subheader("🤖 Real-Time AI SOC Prediction")

        valid_measurement = (
            is_live
            and 2.5 <= voltage <= 4.3
            and -20 <= temperature <= 80
            and abs(current_a) <= 3
        )

        if not valid_measurement:
            message(
                "AI PREDICTION UNAVAILABLE",
                "Sensor data is stale or outside the "
                "configured input validation range.",
                "warn"
            )
        else:
            try:
                soc = predict_soc(
                    voltage,
                    current_a,
                    temperature
                )

                a, b = st.columns(2)

                with a:
                    card(
                        "PREDICTED SOC",
                        f"{soc:.2f}%",
                        "NASA-trained Random Forest model"
                    )
                    st.progress(
                        progress_value(soc),
                        text="Estimated State of Charge"
                    )

                with b:
                    if soc < 20:
                        state = "LOW CHARGE"
                    elif soc < 40:
                        state = "MODERATE CHARGE"
                    else:
                        state = "CHARGE SATISFACTORY"

                    card(
                        "BATTERY CHARGE STATUS",
                        state,
                        "Based on AI SOC estimate"
                    )

                st.caption(
                    "Experimental prediction: the model "
                    "was trained on NASA cells and has "
                    "not been validated for this 18650 cell."
                )

            except Exception as exc:
                message(
                    "SOC MODEL ERROR",
                    str(exc),
                    "danger"
                )

        # -----------------------------------------
        # LIVE FAULT DETECTION
        # -----------------------------------------

        st.subheader("🚨 Live Battery Condition")

        result = detect_fault(
            voltage,
            current_a,
            temperature,
            sensor_ok=is_live
        )

        show_fault(result)

        st.caption(
            "Dashboard alerts are advisory. "
            "The ESP8266 warning logic operates "
            "separately. No physical load cutoff "
            "is controlled by Streamlit."
        )

        # -----------------------------------------
        # LIVE GRAPHS
        # -----------------------------------------

        st.subheader("📈 Live Sensor Graphs")

        history = df.tail(100).copy()

        a, b = st.columns(2)

        with a:
            plot_line(
                history,
                "timestamp",
                "voltage",
                "Battery Voltage (V)",
                "#55adff"
            )

        with b:
            plot_line(
                history,
                "timestamp",
                "current_ma",
                "Battery Current (mA)",
                "#ffcf78"
            )

        a, b = st.columns(2)

        with a:
            plot_line(
                history,
                "timestamp",
                "temperature",
                "Battery Temperature (°C)",
                "#40e0b8"
            )

        with b:
            st.subheader("🔋 Battery Monitoring Summary")

            card(
                "TOTAL SAMPLES",
                len(df),
                "Recent valid measurements"
            )

            card(
                "CURRENT OPERATING MODE",
                (
                    "DISCHARGING"
                    if abs(current_ma) > 1
                    else "NEAR IDLE"
                ),
                "Current sign/direction must be verified"
            )

        # -----------------------------------------
        # SOC HISTORY
        # -----------------------------------------

        st.subheader("📉 AI SOC Prediction History")

        if valid_measurement and SOC_FILE.exists():
            try:
                model = get_soc_model()

                features = history[[
                    "voltage",
                    "current_a",
                    "temperature"
                ]].rename(columns={
                    "voltage": "voltage_v",
                    "temperature": "temperature_c"
                })

                predictions = model.predict(features)

                history["predicted_soc"] = np.clip(
                    predictions, 0, 100
                )

                plot_line(
                    history,
                    "timestamp",
                    "predicted_soc",
                    "Predicted SOC (%)",
                    "#a78bfa",
                    [0, 100]
                )

            except Exception as exc:
                message(
                    "SOC HISTORY ERROR",
                    str(exc),
                    "warn"
                )

        st.download_button(
            "⬇ Download Hardware Data",
            data=df.to_csv(index=False),
            file_name="bms_live_measurements.csv",
            mime="text/csv",
            key="download_live_data"
        )

    live_panel()


# =========================================================
# PAGE 2 - NASA LIVE AI SIMULATION
# =========================================================

elif page == "Live AI Simulation":

    st.subheader("📡 NASA Battery Cycle Replay")

    message(
        "NASA DATASET SIMULATION",
        "Recorded NASA discharge data is replayed. "
        "This page does not use the physical battery.",
        "neutral"
    )

    if not DATASET_FILE.exists():
        st.error("soc_training.csv is missing")
        st.stop()

    if not SOC_FILE.exists() or not SOH_FILE.exists():
        st.error("AI model files are missing")
        st.stop()

    try:
        df = load_nasa_dataset().copy()
        soc_model, soh_model = load_models()
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    required = [
        "battery_id", "cycle", "time_s",
        "voltage_v", "current_a", "temperature_c"
    ]

    if any(col not in df.columns for col in required):
        st.error("NASA dataset is missing required columns")
        st.stop()

    for col in required[1:]:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df = df.dropna(subset=required)

    if df.empty:
        st.error("No valid NASA discharge records")
        st.stop()

    batteries = sorted(df["battery_id"].unique().tolist())

    battery = st.selectbox(
        "Select NASA Battery",
        batteries
    )

    battery_df = df[
        df["battery_id"] == battery
    ].sort_values(
        ["cycle", "time_s"]
    ).reset_index(drop=True)

    cycles = sorted(
        battery_df["cycle"].astype(int).unique().tolist()
    )

    cycle_frames = [
        battery_df[
            battery_df["cycle"].astype(int) == cycle
        ].reset_index(drop=True)
        for cycle in cycles
    ]

    if not cycles:
        st.warning("No discharge cycles found")
        st.stop()

    defaults = {
        "playing": False,
        "cycle_index": 0,
        "sample_index": 0,
        "replay_battery": None
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if st.session_state.replay_battery != battery:
        st.session_state.replay_battery = battery
        st.session_state.cycle_index = 0
        st.session_state.sample_index = 0
        st.session_state.playing = False

    a, b, c, d = st.columns([1, 1, 1, 2])

    with a:
        if st.button("▶ Start", use_container_width=True):
            st.session_state.playing = True

    with b:
        if st.button("⏸ Pause", use_container_width=True):
            st.session_state.playing = False

    with c:
        if st.button("↺ Reset", use_container_width=True):
            st.session_state.playing = False
            st.session_state.cycle_index = 0
            st.session_state.sample_index = 0

    with d:
        speed = st.select_slider(
            "Samples per update",
            options=[1, 2, 5, 10, 20, 50, 100],
            value=20
        )

    @st.fragment(run_every="2s")
    def nasa_replay():

        ci = st.session_state.cycle_index
        si = st.session_state.sample_index

        if st.session_state.playing:
            remaining = speed

            while remaining > 0 and ci < len(cycles):
                available = len(cycle_frames[ci]) - 1 - si

                if remaining <= available:
                    si += remaining
                    remaining = 0
                else:
                    remaining -= available + 1
                    ci += 1
                    si = 0

            if ci >= len(cycles):
                ci = len(cycles) - 1
                si = len(cycle_frames[ci]) - 1
                st.session_state.playing = False

            st.session_state.cycle_index = ci
            st.session_state.sample_index = si

        cycle = cycles[ci]
        replay = cycle_frames[ci]
        row = replay.iloc[si]

        voltage = float(row["voltage_v"])
        current = float(row["current_a"])
        temperature = float(row["temperature_c"])

        try:
            soc = predict_soc(
                voltage, current, temperature
            )
            soh = predict_soh(cycle)
        except Exception as exc:
            st.error(f"AI prediction error: {exc}")
            return

        finished = (
            ci == len(cycles) - 1
            and si == len(replay) - 1
        )

        if st.session_state.playing:
            message(
                "NASA REPLAY RUNNING",
                f"Discharge cycle {cycle}",
                "good"
            )
        elif finished:
            message(
                "REPLAY COMPLETED",
                "All available discharge cycles finished.",
                "good"
            )
        else:
            message(
                "NASA REPLAY PAUSED",
                "Press Start to continue."
            )

        st.write(
            f"**Battery:** {battery} | "
            f"**Cycle:** {cycle} "
            f"({ci + 1}/{len(cycles)}) | "
            f"**Sample:** {si + 1}/{len(replay)}"
        )

        st.progress(
            (si + 1) / len(replay),
            text="Current discharge cycle"
        )

        st.progress(
            (ci + (si + 1) / len(replay)) / len(cycles),
            text="Overall replay progress"
        )

        st.subheader("⚡ Battery Measurements")

        a, b, c, d = st.columns(4)

        with a:
            card("VOLTAGE", f"{voltage:.3f} V")
        with b:
            card("CURRENT", f"{current:.3f} A")
        with c:
            card("TEMPERATURE", f"{temperature:.2f} °C")
        with d:
            card("CYCLE", cycle)

        st.subheader("🤖 AI Predictions")

        a, b = st.columns(2)

        with a:
            card(
                "PREDICTED SOC",
                f"{soc:.2f}%",
                "NASA-trained model"
            )
            st.progress(progress_value(soc))

        with b:
            card(
                "PREDICTED SOH",
                f"{soh:.2f}%",
                "NASA cycle-based model"
            )
            st.progress(progress_value(soh))

        st.subheader("🔋 Battery State")

        a, b = st.columns(2)

        with a:
            card(
                "OPERATING STATE",
                "DISCHARGING",
                "NASA discharge dataset"
            )

        with b:
            card(
                "BATTERY HEALTH",
                battery_health(soh),
                "Based on predicted SOH"
            )

        if soc < 20:
            message(
                "LOW CHARGE",
                f"SOC is {soc:.2f}%",
                "danger"
            )
        elif soc < 40:
            message(
                "MODERATE CHARGE",
                f"SOC is {soc:.2f}%",
                "warn"
            )
        else:
            message(
                "CHARGE SATISFACTORY",
                f"SOC is {soc:.2f}%",
                "good"
            )

        st.subheader("📈 Current Discharge Graphs")

        history = replay.iloc[
            max(0, si - 299):si + 1
        ].copy()

        try:
            features = history[[
                "voltage_v",
                "current_a",
                "temperature_c"
            ]]

            history["predicted_soc"] = np.clip(
                soc_model.predict(features),
                0, 100
            )

            a, b = st.columns(2)

            with a:
                plot_line(
                    history,
                    "time_s",
                    "predicted_soc",
                    "Predicted SOC (%)",
                    "#55adff",
                    [0, 100]
                )

            with b:
                plot_line(
                    history,
                    "time_s",
                    "voltage_v",
                    "Recorded Voltage (V)",
                    "#ffcf78"
                )

        except Exception as exc:
            st.warning(f"Graph error: {exc}")

        st.subheader("📉 Battery Aging Across Cycles")

        try:
            seen_cycles = cycles[:ci + 1]

            soh_values = np.clip(
                soh_model.predict(
                    pd.DataFrame({"cycle": seen_cycles})
                ),
                0, 120
            )

            aging = pd.DataFrame({
                "cycle": seen_cycles,
                "predicted_soh": soh_values
            })

            plot_line(
                aging,
                "cycle",
                "predicted_soh",
                "Predicted SOH vs Cycle",
                "#40e0b8",
                [0, 120]
            )

            initial_soh = predict_soh(cycles[0])
            final_soh = predict_soh(cycles[-1])
            degradation = initial_soh - soh

            st.subheader("🔋 Battery Aging Comparison")

            a, b, c, d = st.columns(4)

            with a:
                card(
                    "INITIAL SOH",
                    f"{initial_soh:.2f}%"
                )
            with b:
                card(
                    "CURRENT SOH",
                    f"{soh:.2f}%"
                )
            with c:
                card(
                    "FINAL-CYCLE SOH",
                    f"{final_soh:.2f}%"
                )
            with d:
                card(
                    "DEGRADATION",
                    f"{degradation:+.2f} pp"
                )

            comparison = pd.DataFrame({
                "Stage": [
                    "Initial",
                    "Current",
                    "Final Cycle"
                ],
                "SOH": [
                    initial_soh,
                    soh,
                    final_soh
                ]
            })

            fig = go.Figure(go.Bar(
                x=comparison["Stage"],
                y=comparison["SOH"],
                marker_color=[
                    "#40e0b8",
                    "#55adff",
                    "#ffcf78"
                ],
                text=[
                    f"{x:.2f}%"
                    for x in comparison["SOH"]
                ],
                textposition="outside"
            ))

            fig.update_layout(
                title="Initial vs Current vs Final SOH",
                paper_bgcolor="#192f4d",
                plot_bgcolor="#192f4d",
                font=dict(color="white"),
                height=350,
                yaxis=dict(range=[0, 130])
            )

            st.plotly_chart(
                fig, use_container_width=True
            )

            st.caption(
                "SOH is estimated from NASA cycle "
                "index only, not from the physical "
                "battery's measured capacity."
            )

        except Exception as exc:
            st.warning(f"Aging analysis error: {exc}")

    nasa_replay()


# =========================================================
# PAGE 3 - FAULT & EMERGENCY RESPONSE
# =========================================================

elif page == "Fault & Emergency Response":

    st.subheader("🚨 Fault & Emergency Response")

    message(
        "FAULT SIMULATION MODE",
        "These are simulated battery conditions. "
        "No physical fault is injected into the battery.",
        "neutral"
    )

    scenarios = {
        "Normal Battery": (3.70, 0.80, 30.0),
        "Low Voltage Warning": (3.10, 0.80, 30.0),
        "Critical Undervoltage": (2.70, 0.80, 30.0),
        "High Voltage Warning": (4.20, 0.80, 30.0),
        "Critical Overvoltage": (4.35, 0.80, 30.0),
        "High Temperature Warning": (3.70, 0.80, 48.0),
        "Critical Overheating": (3.70, 0.80, 65.0),
        "High Current Warning": (3.70, 2.20, 30.0),
        "Critical Overcurrent": (3.70, 3.50, 30.0),
        "Sensor Failure": (3.70, 0.80, 30.0)
    }

    scenario = st.selectbox(
        "Select Battery Condition",
        list(scenarios) + ["Custom Values"]
    )

    if scenario == "Custom Values":
        a, b, c = st.columns(3)

        with a:
            voltage = st.number_input(
                "Voltage (V)",
                min_value=0.0,
                max_value=6.0,
                value=3.70,
                step=0.05
            )

        with b:
            current = st.number_input(
                "Current (A)",
                min_value=-10.0,
                max_value=10.0,
                value=0.80,
                step=0.10
            )

        with c:
            temperature = st.number_input(
                "Temperature (°C)",
                min_value=-20.0,
                max_value=120.0,
                value=30.0,
                step=1.0
            )
    else:
        voltage, current, temperature = scenarios[scenario]

    sensor_ok = scenario != "Sensor Failure"

    st.subheader("⚡ Simulated Measurements")

    a, b, c = st.columns(3)

    with a:
        card("VOLTAGE", f"{voltage:.2f} V")
    with b:
        card("CURRENT", f"{current:.2f} A")
    with c:
        card("TEMPERATURE", f"{temperature:.2f} °C")

    result = detect_fault(
        voltage,
        current,
        temperature,
        sensor_ok
    )

    st.subheader("🧠 Automatic Fault Analysis")
    show_fault(result)

    st.subheader("📝 Fault History")

    if st.button(
        "💾 Save Simulation Event",
        use_container_width=True
    ):
        try:
            save_fault(
                result,
                voltage,
                current,
                temperature
            )
            st.success("Fault event saved successfully")
        except Exception as exc:
            st.error(str(exc))

    if FAULT_FILE.exists():
        try:
            fault_df = pd.read_csv(FAULT_FILE)

            if not fault_df.empty:
                st.dataframe(
                    fault_df.tail(20).iloc[::-1],
                    use_container_width=True
                )

                st.download_button(
                    "⬇ Download Fault History",
                    fault_df.to_csv(index=False),
                    file_name="fault_history.csv",
                    mime="text/csv"
                )
        except Exception as exc:
            st.warning(str(exc))
    else:
        st.info("No saved fault events yet.")

    st.subheader("📍 Emergency Assistance")

    message(
        "PLANNED SOFTWARE FEATURE",
        "Nearby EV service station lookup and "
        "driver-confirmed emergency notification "
        "are planned. No GPS hardware is installed.",
        "neutral"
    )


# =========================================================
# PAGE 4 - BATTERY AGING ANALYSIS
# =========================================================

elif page == "Battery Aging Analysis":

    st.subheader("🔋 AI Battery Aging Analysis")

    message(
        "NASA CYCLE-BASED SOH",
        "This analysis uses the trained NASA SOH "
        "model, not physical battery measurements."
    )

    if not DATASET_FILE.exists() or not SOH_FILE.exists():
        st.error("NASA dataset or SOH model is missing")
        st.stop()

    try:
        df = load_nasa_dataset()

        batteries = sorted(
            df["battery_id"].unique().tolist()
        )

        battery = st.selectbox(
            "Select NASA Battery",
            batteries,
            key="aging_battery"
        )

        subset = df[df["battery_id"] == battery]

        cycles = sorted(
            pd.to_numeric(
                subset["cycle"], errors="coerce"
            ).dropna().astype(int).unique().tolist()
        )

        if not cycles:
            st.warning("No cycles available")
            st.stop()

        current_cycle = st.select_slider(
            "Select Discharge Cycle",
            options=cycles,
            value=cycles[-1]
        )

        initial = predict_soh(cycles[0])
        current = predict_soh(current_cycle)
        final = predict_soh(cycles[-1])

        degradation = initial - current

        a, b, c, d = st.columns(4)

        with a:
            card("INITIAL SOH", f"{initial:.2f}%")
        with b:
            card("CURRENT SOH", f"{current:.2f}%")
        with c:
            card("FINAL-CYCLE SOH", f"{final:.2f}%")
        with d:
            card(
                "DEGRADATION",
                f"{degradation:+.2f} pp"
            )

        model = load_models()[1]

        predictions = np.clip(
            model.predict(
                pd.DataFrame({"cycle": cycles})
            ),
            0, 120
        )

        aging = pd.DataFrame({
            "cycle": cycles,
            "predicted_soh": predictions
        })

        plot_line(
            aging,
            "cycle",
            "predicted_soh",
            "Battery SOH vs Discharge Cycle",
            "#40e0b8",
            [0, 120]
        )

        comparison = pd.DataFrame({
            "Stage": [
                "Initial",
                "Current",
                "Final"
            ],
            "SOH": [
                initial,
                current,
                final
            ]
        })

        fig = go.Figure(go.Bar(
            x=comparison["Stage"],
            y=comparison["SOH"],
            marker_color=[
                "#40e0b8",
                "#55adff",
                "#ffcf78"
            ],
            text=[
                f"{v:.2f}%"
                for v in comparison["SOH"]
            ],
            textposition="outside"
        ))

        fig.update_layout(
            title="SOH Comparison",
            paper_bgcolor="#192f4d",
            plot_bgcolor="#192f4d",
            font=dict(color="white"),
            height=350,
            yaxis=dict(range=[0, 130])
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        if degradation > 0.01:
            message(
                "BATTERY AGING DETECTED",
                f"Predicted SOH decreased by "
                f"{degradation:.2f} percentage points.",
                "warn"
            )
        elif degradation < -0.01:
            message(
                "MODEL VARIATION",
                "SOH increased in the model. "
                "This does not establish physical "
                "battery recovery."
            )
        else:
            message(
                "NO PREDICTED SOH CHANGE",
                "The model currently predicts "
                "approximately the same SOH.",
                "good"
            )

    except Exception as exc:
        st.error(f"Battery aging error: {exc}")


# =========================================================
# PAGE 5 - DATASET EXPLORER
# =========================================================

elif page == "Dataset Explorer":

    st.subheader("📚 NASA Battery Dataset Explorer")

    if not DATASET_FILE.exists():
        st.error("soc_training.csv not found")
        st.stop()

    try:
        df = load_nasa_dataset()

        a, b, c = st.columns(3)

        with a:
            st.metric(
                "Total Samples",
                f"{len(df):,}"
            )

        with b:
            st.metric(
                "NASA Batteries",
                df["battery_id"].nunique()
            )

        with c:
            st.metric(
                "Discharge Cycles",
                df.groupby(
                    ["battery_id", "cycle"]
                ).ngroups
            )

        battery_options = sorted(
            df["battery_id"].unique().tolist()
        )

        selected = st.selectbox(
            "Filter Battery",
            ["All"] + battery_options
        )

        if selected != "All":
            display_df = df[
                df["battery_id"] == selected
            ]
        else:
            display_df = df

        st.dataframe(
            display_df.head(500),
            use_container_width=True
        )

        st.download_button(
            "⬇ Download Filtered Dataset",
            display_df.to_csv(index=False),
            file_name="nasa_battery_data.csv",
            mime="text/csv"
        )

        message(
            "DATASET INFORMATION",
            "Processed NASA discharge records. "
            "Charging and impedance experiments "
            "are not included."
        )

    except Exception as exc:
        st.error(str(exc))


# =========================================================
# PAGE 6 - HARDWARE SENSORS
# =========================================================

elif page == "Hardware Sensors":

    st.subheader("🔌 ESP8266 Hardware Sensor Monitoring")

    message(
        "PHYSICAL HARDWARE",
        "This page displays real sensor readings "
        "from your ESP8266, INA226 and DS18B20.",
        "neutral"
    )

    @st.fragment(run_every="2s")
    def hardware_panel():

        df, error = read_live_data()

        if error:
            message(
                "SENSOR DATA UNAVAILABLE",
                error,
                "warn"
            )
            return

        latest = df.iloc[-1]

        age = (
            datetime.now()
            - latest["timestamp"].to_pydatetime()
        ).total_seconds()

        if -5 <= age <= 10:
            message(
                "LIVE SENSOR CONNECTION",
                "ESP8266 readings are updating.",
                "good"
            )
        else:
            message(
                "OLD SENSOR DATA",
                "Check the Python serial reader.",
                "warn"
            )

        a, b, c = st.columns(3)

        with a:
            card(
                "INA226 VOLTAGE",
                f"{latest['voltage']:.3f} V"
            )

        with b:
            card(
                "INA226 CURRENT",
                f"{latest['current_ma']:.2f} mA"
            )

        with c:
            card(
                "DS18B20 TEMPERATURE",
                f"{latest['temperature']:.2f} °C"
            )

        a, b = st.columns(2)

        with a:
            plot_line(
                df.tail(100),
                "timestamp",
                "voltage",
                "Live Voltage (V)",
                "#55adff"
            )

        with b:
            plot_line(
                df.tail(100),
                "timestamp",
                "temperature",
                "Live Temperature (°C)",
                "#40e0b8"
            )

        plot_line(
            df.tail(100),
            "timestamp",
            "current_ma",
            "Live Current (mA)",
            "#ffcf78"
        )

        st.subheader("🚨 Hardware Monitoring Status")

        result = detect_fault(
            latest["voltage"],
            latest["current_a"],
            latest["temperature"],
            sensor_ok=(-5 <= age <= 10)
        )

        show_fault(result)

    hardware_panel()


# =========================================================
# PAGE 7 - MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    st.subheader("🧠 AI Model Performance")

    a, b = st.columns(2)

    with a:
        st.metric(
            "SOC Mean Absolute Error",
            "9.49 percentage points"
        )

        st.metric(
            "SOC R²",
            "0.846"
        )

    with b:
        st.metric(
            "SOH Mean Absolute Error",
            "2.45 percentage points"
        )

        st.metric(
            "SOH R²",
            "0.864"
        )

    st.subheader("🤖 AI Model Information")

    card(
        "SOC MODEL",
        "Random Forest",
        "Voltage, current and temperature inputs"
    )

    card(
        "SOH MODEL",
        "Random Forest",
        "NASA discharge cycle index input"
    )

    message(
        "MODEL VALIDATION",
        "These performance values are from "
        "held-out NASA B0018 evaluation. "
        "The physical 18650 battery has not "
        "been independently validated.",
        "neutral"
    )

    st.subheader("📊 System Capabilities")

    capabilities = pd.DataFrame({
        "Feature": [
            "NASA SOC prediction",
            "NASA SOH prediction",
            "Battery aging comparison",
            "Real-time voltage monitoring",
            "Real-time current monitoring",
            "Real-time temperature monitoring",
            "Hardware-based SOC inference",
            "Fault detection",
            "Emergency response simulation",
            "Physical battery load cutoff",
            "GPS emergency assistance"
        ],
        "Status": [
            "Implemented",
            "Implemented",
            "Implemented",
            "Implemented",
            "Implemented",
            "Implemented",
            "Experimental",
            "Implemented",
            "Implemented",
            "Not available",
            "Planned"
        ]
    })

    st.dataframe(
        capabilities,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "AI-Based Predictive EV Battery Management System | "
    "ESP8266 + INA226 + DS18B20 | "
    "Python AI Models | NASA Dataset | "
    "Live Hardware Monitoring | "
    "Educational Prototype"
)
