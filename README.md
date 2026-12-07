# Banknote Authentication System

A Streamlit web application that predicts whether a banknote is **Genuine** or **Forged** from four statistical measurements using a K-Nearest Neighbors (KNN) classifier.

## Project Structure

- `app.py` — Streamlit UI, model loading, feature scaling, and prediction logic.
- `banknote_model.pkl` — Pickled dictionary containing the trained `KNeighborsClassifier(n_neighbors=1)` (`"model"`) and `StandardScaler()` (`"scaler"`).
- `requirements.txt` — Python dependencies (`streamlit`, `numpy`, `scikit-learn`).

## Prerequisites

- Python 3.8+

## Setup & Usage

1. Create and activate a virtual environment (or use the existing `.venv` if already configured):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install the dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Run the Streamlit app:

   ```powershell
   streamlit run app.py
   ```

## How It Works

1. The app loads `banknote_model.pkl` via `@st.cache_resource` and extracts the saved `model` and `scaler`.
2. Users enter four numerical measurements in the UI:
   - **Variance**
   - **Skewness**
   - **Curtosis**
   - **Entropy**
3. When **Predict Banknote** is clicked, the inputs are scaled with `scaler.transform(...)` and passed to `model.predict(...)`:
   - `0` → **Genuine Banknote**
   - `1` (non-zero) → **Forged Banknote**

> **Note:** `banknote_model.pkl` was serialized with `scikit-learn` `1.6.1`. Running with a newer `scikit-learn` version may emit an `InconsistentVersionWarning` when unpickling.
