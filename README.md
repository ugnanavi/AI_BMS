\# AI-Based Real-Time Predictive Battery Management System for Electric Vehicles



\## Project Overview



This final-year engineering project integrates Artificial Intelligence,

Machine Learning and Embedded Systems for intelligent battery monitoring

in electric vehicle applications.



The system uses Random Forest Regression to estimate the State of Charge

(SOC) and State of Health (SOH) of lithium-ion batteries, along with

a single-cell hardware prototype and an interactive Streamlit dashboard.



\## Objectives



\- Monitor battery voltage, current and temperature.

\- Estimate battery State of Charge using Machine Learning.

\- Analyse battery State of Health and degradation.

\- Demonstrate battery fault detection and warning mechanisms.

\- Integrate hardware measurements with an interactive dashboard.



\## Hardware Components



| Component | Purpose |

|---|---|

| ESP8266 NodeMCU | Sensor data acquisition |

| INA226 | Voltage and current monitoring |

| DS18B20 | Temperature monitoring |

| 18650 Lithium-ion Battery | 3.7 V, 2000 mAh battery |

| 100 Ohm Resistor | Battery discharge load |

| 4.7k Ohm Resistor | One-Wire pull-up resistor |

| LED | Warning indication |



\## Software and Technologies



\- Python

\- Visual Studio Code

\- Arduino IDE

\- Scikit-learn

\- Pandas

\- NumPy

\- Matplotlib

\- PySerial

\- Streamlit

\- Pickle



\## Dataset



The NASA Lithium-ion Battery Dataset was used for training

and evaluating the machine learning models.



The dataset contains experimental battery measurements collected

during repeated charging and discharging cycles.



\## Machine Learning Algorithm



\- Learning Type: Supervised Learning

\- Algorithm: Random Forest Regression



| Model | Input Parameters | Output |

|---|---|---|

| SOC | Voltage, Current, Temperature | State of Charge |

| SOH | Battery Cycle Number | State of Health |



\## Model Performance



| Evaluation Metric | SOC Model | SOH Model |

|---|---|---|

| Mean Absolute Error (MAE) | 9.49 | 2.45 |

| R-squared Score | 0.846 | 0.864 |



MAE values are expressed in percentage points.

These results were obtained through dataset-based evaluation.



\### SOC Actual vs Predicted



!\[SOC Prediction](SOC\_Actual\_vs\_Predicted.png)



\### SOH Prediction and Battery Aging



!\[SOH Prediction](SOH\_Prediction\_Battery\_Aging.png)



\## Dashboard Features



The Streamlit dashboard consists of seven modules:



1\. Live Hardware + AI

2\. Live AI Simulation

3\. Fault and Emergency Response Simulation

4\. Battery Aging Analysis

5\. Dataset Explorer

6\. Hardware Sensors

7\. Model Performance



\## Project Workflow



NASA Battery Dataset

→ Data Preprocessing

→ Feature Extraction

→ Random Forest Model Training

→ SOC and SOH Estimation

→ Streamlit Dashboard



Hardware Prototype

→ Sensor Data Acquisition

→ ESP8266

→ USB Serial Communication

→ Python

→ Battery Monitoring and SOC Estimation



\## Project Files



| File | Description |

|---|---|

| dashboard.py | Interactive Streamlit dashboard |

| prepare\_dataset.py | Dataset preprocessing |

| train\_soc\_soh.py | SOC and SOH model training |

| train\_ai.py | Machine learning training |

| live\_sensor\_reader.py | Real-time hardware data acquisition |

| serial\_reader.py | Serial communication |

| adas\_simulation.py | Software-based fault response simulation |

| main.py | Application entry script |

| requirements.txt | Python dependencies |



\## Installation and Execution



Install the required Python libraries:



```bash

pip install -r requirements.txt

```



After obtaining and preparing the required NASA battery data,

train the machine learning models:



```bash

python train\_soc\_soh.py

```



For live hardware monitoring, connect the ESP8266 and run:



```bash

python live\_sensor\_reader.py

```



Launch the dashboard in a separate terminal:



```bash

python -m streamlit run dashboard.py

```



\## Dataset and Model Availability



The raw NASA dataset and trained model files are not included

in the initial repository.



The required datasets and models must be prepared before

running the complete application.



\## Limitations



\- The hardware is a single-cell educational prototype.

\- SOH estimation is based on historical battery cycle data.

\- Live SOC estimation requires further hardware validation.

\- Emergency protection mechanisms are demonstrated through simulation.

\- The prototype is not a production-ready EV battery management system.



\## Future Scope



\- Multi-cell battery monitoring

\- Automatic battery protection

\- Wireless battery monitoring

\- Advanced battery degradation prediction

\- Cloud-based battery monitoring

\- EV-scale implementation and validation



\## Acknowledgements



Special thanks to NASA for providing experimental battery data,

and to our project guide, faculty members and teammates for

their continuous support throughout this project.



\## Academic Project



Department of Electronics and Communication Engineering



Cambridge Institute of Technology, Bengaluru



Academic Year: 2026-2027



