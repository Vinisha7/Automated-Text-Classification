import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.append(os.path.abspath("src"))

from prediction.predict import load_model, predict_text


tokenizer = None
model = None
device = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global tokenizer, model, device

    print("Loading text classification model...")
    tokenizer, model, device = load_model()
    print("Model loaded successfully.")

    yield

    print("API shutting down.")


app = FastAPI(
    title="Automated Text Classification API",
    description=(
        "Classifies news and research text into World, Sports, "
        "Business, or Sci/Tech."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class PredictionRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=3,
        max_length=5000,
        examples=[
            "Microsoft launched a new artificial intelligence platform."
        ],
    )


class PredictionResponse(BaseModel):
    category: str
    confidence: float


@app.get("/")
def root():
    return {
        "message": "Automated Text Classification API is running.",
        "docs": "/docs",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(device),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if model is None or tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="The classification model is not loaded.",
        )

    try:
        category, confidence = predict_text(
            request.text,
            tokenizer,
            model,
            device,
        )

        return PredictionResponse(
            category=category,
            confidence=round(confidence, 4),
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        ) from error