

\# FaultLens

\### Explainable Predictive Maintenance System



FaultLens is a machine-learning-based predictive maintenance application that estimates machine failure probability from operating conditions.



\## Features

\- Interactive machine condition simulator

\- Failure probability estimation using Random Forest

\- Adjustable classification threshold

\- Machine operating parameter visualisation

\- Explainable ML development using SHAP

\- Anomaly detection using Isolation Forest



\## Technology Stack

\- Python

\- Pandas and NumPy

\- Scikit-learn

\- Streamlit

\- Joblib

\- SHAP

\- Matplotlib and Plotly



\## Dataset

This project uses the AI4I 2020 Predictive Maintenance Dataset.



Source: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset



\## Running Locally



1\. Clone this repository.

2\. Install dependencies:



&#x20;  ```bash

&#x20;  pip install -r requirements.txt

&#x20;  ```



3\. Launch the application:



&#x20;  ```bash

&#x20;  streamlit run app.py

&#x20;  ```



\## Project Structure



```text

FaultLens/

├── app.py

├── requirements.txt

├── README.md

├── data/

│   └── ai4i2020.csv

├── models/

│   ├── faultlens\_random\_forest.pkl

│   └── decision\_threshold.txt

└── src/

&#x20;   ├── train\_model.py

&#x20;   ├── tune\_threshold.py

&#x20;   ├── anomaly\_detection.py

&#x20;   ├── explain\_model.py

&#x20;   └── explore\_data.py

```



\## Important Note

FaultLens demonstrates predictive maintenance using a public benchmark dataset. Its predictions represent statistical patterns learned from that dataset and should not be interpreted as physical diagnoses or guaranteed real-world forecasts.



\---

Developed as a machine learning and predictive maintenance project.



