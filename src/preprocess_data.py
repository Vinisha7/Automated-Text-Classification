import pandas as pd
import re
import os

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

train_df = pd.read_csv("data/raw/ag_news_train.csv")
test_df = pd.read_csv("data/raw/ag_news_test.csv")

train_df["clean_text"] = train_df["text"].apply(clean_text)
test_df["clean_text"] = test_df["text"].apply(clean_text)

os.makedirs("data/processed", exist_ok=True)

train_df.to_csv("data/processed/train_clean.csv", index=False)
test_df.to_csv("data/processed/test_clean.csv", index=False)

print("Preprocessing completed.")
print(train_df[["text", "clean_text", "category"]].head())