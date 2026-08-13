import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

train_df = pd.read_csv("data/processed/train_clean.csv")
test_df = pd.read_csv("data/processed/test_clean.csv")

X_train = train_df["clean_text"]
y_train = train_df["category"]

X_test = test_df["clean_text"]
y_test = test_df["category"]

vectorizer = TfidfVectorizer(max_features=5000)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

predictions = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, predictions))

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/baseline_model.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("Baseline model saved successfully.")