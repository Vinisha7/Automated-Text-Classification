import os
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.append(os.path.abspath("src"))

MODEL_PATH = os.path.join("models", "bert_text_classifier")

LABEL_NAMES = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech",
}


def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

    model.to(device)
    model.eval()

    return tokenizer, model, device


def predict_text(text, tokenizer, model, device):
    if not text.strip():
        raise ValueError("Text cannot be empty.")

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )

    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)

    predicted_id = int(torch.argmax(probabilities, dim=1).item())
    confidence = float(probabilities[0][predicted_id].item())

    return LABEL_NAMES[predicted_id], confidence


if __name__ == "__main__":
    tokenizer, model, device = load_model()

    sample_text = "Apple announced a new artificial intelligence processor."

    category, confidence = predict_text(
        sample_text,
        tokenizer,
        model,
        device,
    )

    print("Text:", sample_text)
    print("Predicted category:", category)
    print(f"Confidence: {confidence:.2%}")