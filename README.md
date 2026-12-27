# 🌱 EcoWatt AI
### Smart Energy Consumption Forecasting & Sustainability Analytics

**Predict Smarter. Consume Less. Build a Greener Future.**

EcoWatt AI is an interactive AI-powered energy analytics platform that uses deep learning to forecast electricity consumption, analyze energy usage patterns, estimate carbon emissions, and explore sustainable energy scenarios.

## 🚀 Features

- **Energy Dashboard:** Interactive electricity consumption overview.
- **AI Forecasting:** LSTM-based hourly energy demand forecasting.
- **Energy Analytics:** Daily, weekly, and hourly consumption patterns.
- **Carbon Tracker:** Illustrative CO₂ emission estimation.
- **Green Insights:** Rule-based energy-saving recommendations.
- **Energy Simulator:** Explore hypothetical energy-saving scenarios.
- **Data Export:** Download forecast results as CSV.

## 🧠 Machine Learning

The project uses a Long Short-Term Memory (LSTM) neural network implemented with PyTorch to forecast future electricity consumption from historical time-series data.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| PyTorch | LSTM deep learning |
| Pandas | Data processing |
| NumPy | Numerical computation |
| Scikit-learn | Preprocessing and evaluation |
| Plotly | Interactive visualization |
| Streamlit | Web application |

## 📊 Dataset

- Generated programmatically using Python.
- Hourly synthetic energy consumption records.
- Temperature and seasonal patterns.
- Solar generation estimates.
- Grid electricity import estimates.
- No Kaggle dataset or external dataset download.

**Note:** The generated data is synthetic and intended for educational experimentation, not real-world energy measurement.

## 📁 Project Structure

```text
EcoWatt-AI/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── generate_data.py
├── models/
│   └── lstm_model.py
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── forecast.py
│   └── evaluation.py
├── utils/
│   ├── carbon.py
│   └── recommendations.py
└── assets/
    └── style.css
```

## ⚙️ Installation

```bash
git clone https://github.com/kratikavyas227/EcoWatt-AI.git
cd EcoWatt-AI

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
```

## ▶️ Run the Application

Generate the synthetic dataset:

```bash
python data/generate_data.py
```

Train the LSTM model:

```bash
python -m src.train
```

Launch Streamlit:

```bash
streamlit run app.py
```

## 🌍 Sustainability Disclaimer

Carbon calculations use an illustrative emissions factor and are not verified measurements of avoided emissions. Forecasts and environmental estimates are educational demonstrations.

## 👨‍💻 Author

**Kratika Vyas**

M.Tech Computational Materials Engineering  
Indian Institute of Technology Roorkee

GitHub: https://github.com/kratikavyas227

## 📄 License

MIT License (if an MIT LICENSE file is included in this repository).