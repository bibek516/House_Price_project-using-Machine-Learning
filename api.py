from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def home():
    return {"message": "House Price Prediction API is running"}

@app.get("/model-info")
def model_info():
    return {
        "model": "XGBoost",
        "r2_score": 0.8291,
        "mae_lakhs": 21.01
    }