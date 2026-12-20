# HPLC Column Health & RUL Prediction Dashboard
https://hplc-column-rul-dashboardgit-jf6iuhndr5czvmpztbqvr8.streamlit.app

An interactive **Streamlit** application that monitors HPLC column degradation and predicts **Remaining Useful Life (RUL)** using both classical regression and **XGBoost** machine learning.

## Key Features
- **$V_0$ Normalization:** Calculates effective column volumes based on column geometry (length, ID, porosity).
- **Stress Factor Modeling ($K_{stress}$):** Weights column volume by pH, temperature, pressure, and matrix stress.
- **Mobile Phase Viscosity Correction:** Normalizes backpressure ($\Delta P$) across varying organic ratios (ACN/MeOH) and temperatures.
- **Dual RUL Forecasting:** Compares linear/exponential regression trends against a trained **XGBoost** regressor (`rul_model.joblib`).
- **Diagnostic Alerts:** Flags potential frit clogging, chemical degradation, and channeling.
- **CSV Column Mapping:** Flexible uploader supporting custom chromatography data exports.

## Project Structure
- `app.py` — Main Streamlit dashboard and calculation engine.
- `ml_rul.py` — Synthetic multi-column dataset generator & Random Forest / XGBoost training pipeline (`GroupShuffleSplit` validation).
- `rul_model.joblib` — Pre-trained XGBoost RUL model.
- `hplc_ornek_veriler.csv` — Sample 150-injection dataset for testing.

## Quick Start
```bash
pip install -r requirements.txt
streamlit run app.py
```
"Bu uygulama eğitim ve portföy amaçlı bir prototiptir; gerçek laboratuvar/GMP kararları için tek başına kullanılmamalıdır."
"This application is a prototype intended for educational and portfolio purposes; it should not be used on its own for actual laboratory or GMP-related decisions."
