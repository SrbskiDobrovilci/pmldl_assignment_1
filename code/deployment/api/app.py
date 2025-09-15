from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import joblib
import os
from model import predict_sentiment  # Import the model function

app = FastAPI(title="Sentiment Analysis API", version="1.0")

class TextInput(BaseModel):
    text: str

class PredictionOutput(BaseModel):
    prediction: str
    confidence: float
    sentiment: str

@app.get("/")
async def root():
    return {"message": "Sentiment Analysis API is running"}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.post("/predict", response_model=PredictionOutput)
async def predict_sentiment_endpoint(input_data: TextInput):
    try:
        # Call the model prediction function
        prediction, confidence = predict_sentiment(input_data.text)
        
        # Convert to human-readable sentiment
        sentiment = "positive" if prediction == 1 else "negative"
        
        return PredictionOutput(
            prediction=str(prediction),
            confidence=float(confidence),
            sentiment=sentiment
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)