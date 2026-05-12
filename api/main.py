from fastapi import FastAPI
from api.schema import LoanInput
from api.prediction import predict

app = FastAPI(
    title="Loan Default Prediction API",
    description="Predicts whether a loan will default",
    version="1.0"
)


@app.get("/")
def home():
    return {"message": "Loan Default Prediction API is running ✅"}


@app.post("/predict")
def predict_loan_default(data: LoanInput):

    # ✅ Convert input (Pydantic v2)
    result = predict(data.model_dump())

    probability = result["probability"]

    # ✅ Apply threshold
    threshold = 0.6
    adjusted_prediction = int(probability > threshold)

    # ✅ Business logic
    if probability < 0.3:
        risk = "Low"
    elif probability < 0.6:
        risk = "Medium"
    else:
        risk = "High"

    return {
        "prediction": "Default" if adjusted_prediction == 1 else "Non-Default",
        "default_probability": round(probability, 4),
        "risk_level": risk
    }