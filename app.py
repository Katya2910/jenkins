import pickle
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

app = FastAPI()

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

class HouseFeatures(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float

@app.get("/")
def root():
    return {"status": "healthy"}

@app.post("/predict")
def predict(features: HouseFeatures):
    input_df = pd.DataFrame([features.dict()])
    prediction = model.predict(input_df)[0]
    return {"predicted_median_house_value": float(prediction)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)