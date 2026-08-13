from datasets import load_dataset
import pandas as pd
import os

dataset = load_dataset("fancyzhx/ag_news")

label_names = ["World", "Sports", "Business", "Sci/Tech"]

train_df = pd.DataFrame(dataset["train"])
test_df = pd.DataFrame(dataset["test"])

train_df["category"] = train_df["label"].apply(lambda x: label_names[x])
test_df["category"] = test_df["label"].apply(lambda x: label_names[x])

os.makedirs("data/raw", exist_ok=True)

train_df.to_csv("data/raw/ag_news_train.csv", index=False)
test_df.to_csv("data/raw/ag_news_test.csv", index=False)

print("Dataset saved successfully.")
print("Train file: data/raw/ag_news_train.csv")
print("Test file: data/raw/ag_news_test.csv")
print(train_df.head())