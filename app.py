from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# Load model at startup
model = joblib.load("model/house_price_rf_model.pkl")

app = FastAPI(title="House Price Prediction API")

# Input schema
class HouseFeatures(BaseModel):
    LotArea: float
    OverallQual: int
    OverallCond: int
    YearBuilt: int
    GrLivArea: float
    BedroomAbvGr: int
    FullBath: int
    TotRmsAbvGrd: int

@app.get("/")
def home():
    return {"message": "House Price Prediction API is running"}

@app.post("/predict")
def predict_price(data: HouseFeatures):
    # Convert input to DataFrame
    input_df = pd.DataFrame([data.dict()])
    
    # Predict
    prediction = model.predict(input_df)[0]
    
    return {
        "predicted_house_price": round(float(prediction), 2)
    }
