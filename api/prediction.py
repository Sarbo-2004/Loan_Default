from fastapi import FastAPI
import joblib
import pandas as pd

# ======================================================
# LOAD MODEL (runs once at startup)
# ======================================================

app = FastAPI()

model = joblib.load(r"D:\OneDrive - Coforge Limited\Desktop\capstone1\models\loan_default_model.pkl")

EXPECTED_COLUMNS = list(
    model.named_steps["preprocess"].feature_names_in_
)

# ✅ your tuned threshold (set correctly)
THRESHOLD = 0.6


# ======================================================
# HEALTH CHECK
# ======================================================

@app.get("/")
def home():
    return {"message": "Loan Default Prediction API is running ✅"}


# ======================================================
# PREDICTION ENDPOINT
# ======================================================

@app.post("/predict")
def predict(data: dict):

    df = pd.DataFrame([data])

    # 🔥 Get column types from training pipeline
    numeric_cols = model.named_steps["preprocess"].transformers_[0][2]
    categorical_cols = model.named_steps["preprocess"].transformers_[1][2]

    # ✅ Fill missing columns correctly
    for col in EXPECTED_COLUMNS:
        if col not in df.columns:
            if col in numeric_cols:
                df[col] = 0          # ✅ numeric → fill with number
            else:
                df[col] = "missing"  # ✅ categorical → fill with string

    # ✅ Align column order
    df = df[EXPECTED_COLUMNS]

    # ✅ Predict
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    return {
        "prediction": int(prediction),
        "probability": float(probability)
    }