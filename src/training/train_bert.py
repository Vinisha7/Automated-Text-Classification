import os
import sys
import torch
from torch.utils.data import DataLoader, Subset
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, classification_report

sys.path.append(os.path.abspath("src"))

from utils.dataset import NewsDataset
from utils.config import (
    TRAIN_FILE,
    TEST_FILE,
    MODEL_NAME,
    MAX_LENGTH,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    NUM_CLASSES,
    MODEL_SAVE_PATH,
)

label_map = {
    "World": 0,
    "Sports": 1,
    "Business": 2,
    "Sci/Tech": 3,
}


def train_bert():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = NewsDataset(
        TRAIN_FILE,
        tokenizer,
        MAX_LENGTH,
        label_map
    )

    test_dataset = NewsDataset(
        TEST_FILE,
        tokenizer,
        MAX_LENGTH,
        label_map
    )

    # Use smaller subsets so training finishes faster
    train_size = min(2000, len(train_dataset))
    test_size = min(500, len(test_dataset))

    train_dataset = Subset(train_dataset, range(train_size))
    test_dataset = Subset(test_dataset, range(test_size))

    print("Training samples:", len(train_dataset))
    print("Testing samples:", len(test_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=8,
        num_workers=0
    )

    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_CLASSES
    )

    model.to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    for epoch in range(2):

        print(f"\nEpoch {epoch + 1}/2")

        model.train()
        total_loss = 0

        for batch_index, batch in enumerate(train_loader):

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss
            total_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Show progress every 10 batches
            if (batch_index + 1) % 10 == 0:
                print(
                    f"Batch {batch_index + 1}/{len(train_loader)} "
                    f"- Loss: {loss.item():.4f}"
                )

        avg_loss = total_loss / len(train_loader)

        print(
            f"Epoch {epoch + 1} completed - "
            f"Average Loss: {avg_loss:.4f}"
        )

    print("\nEvaluating model...")

    model.eval()

    predictions = []
    actual_labels = []

    with torch.no_grad():

        for batch_index, batch in enumerate(test_loader):

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            preds = torch.argmax(
                outputs.logits,
                dim=1
            )

            predictions.extend(
                preds.cpu().numpy()
            )

            actual_labels.extend(
                labels.cpu().numpy()
            )

    accuracy = accuracy_score(
        actual_labels,
        predictions
    )

    print("\nBERT Accuracy:", accuracy)

    print("\nClassification Report:")

    print(
        classification_report(
            actual_labels,
            predictions
        )
    )

    os.makedirs(
        MODEL_SAVE_PATH,
        exist_ok=True
    )

    model.save_pretrained(
        MODEL_SAVE_PATH
    )

    tokenizer.save_pretrained(
        MODEL_SAVE_PATH
    )

    print(
        "\nBERT model saved successfully at:",
        MODEL_SAVE_PATH
    )


if __name__ == "__main__":
    train_bert()