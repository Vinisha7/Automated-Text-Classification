import pandas as pd

train_df = pd.read_csv("data/raw/ag_news_train.csv")
test_df = pd.read_csv("data/raw/ag_news_test.csv")

print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)

print("\nFirst 5 rows:")
print(train_df.head())

print("\nCategory count:")
print(train_df["category"].value_counts())

print("\nMissing values:")
print(train_df.isnull().sum())