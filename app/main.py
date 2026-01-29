from fastapi import FastAPI
import joblib

app = FastAPI()
model = joblib.load("app/model.joblib")

@app.get("/")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(income: float, debt_ratio: float):
    pred = model.predict([[income, debt_ratio]])[0]
    prob = model.predict_proba([[income, debt_ratio]])[0][1]

    return {
        "default_prediction": int(pred),
        "default_probability": round(prob, 3)
    }
