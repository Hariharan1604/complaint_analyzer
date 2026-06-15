import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import os

os.makedirs("model", exist_ok=True)

df = pd.read_csv("data/complaints.csv")

# --- Category Classifier ---
X = df["text"]
y_cat = df["category"]
y_urg = df["urgency"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.2, random_state=42
)

category_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
    ("clf", LogisticRegression(max_iter=200))
])

category_pipeline.fit(X_train, y_train)
y_pred = category_pipeline.predict(X_test)
print("=== Category Classifier ===")
print(classification_report(y_test, y_pred))

# --- Urgency Classifier ---
X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X, y_urg, test_size=0.2, random_state=42
)

urgency_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
    ("clf", LogisticRegression(max_iter=200))
])

urgency_pipeline.fit(X_train2, y_train2)
y_pred2 = urgency_pipeline.predict(X_test2)
print("=== Urgency Classifier ===")
print(classification_report(y_test2, y_pred2))

# --- Save Models ---
joblib.dump(category_pipeline, "model/category_classifier.joblib")
joblib.dump(urgency_pipeline, "model/urgency_classifier.joblib")

print("\nModels saved to /model/")