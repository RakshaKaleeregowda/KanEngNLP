
from pathlib import Path
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from text_analyzer import TextAnalyzer

ROOT = Path(__file__).resolve().parent.parent

# Load the saved sentiment model
model = joblib.load(
    ROOT / "models" / "combined_word_char_tfidf.joblib"
)

# Create TextAnalyzer without initializing the semantic model.
# We only need its sentiment prediction method here.
analyzer = TextAnalyzer.__new__(TextAnalyzer)
analyzer.sentiment_model = model

# Load the same test dataset
test_df = pd.read_csv(
    ROOT / "data" / "processed" / "deduplicated" / "test_deduplicated.csv"
)

X_test = test_df["text"].fillna("").astype(str)
y_test = test_df["sentiment"]

# Run the complete app sentiment logic
y_pred = [analyzer.predict_sentiment(text) for text in X_test]

labels = ["negative", "positive", "mixed"]

# Calculate metrics
print("\n===== COMPLETE APP SENTIMENT EVALUATION =====")
print("Total test samples:", len(test_df))
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Macro F1: {f1_score(y_test, y_pred, average='macro'):.4f}")
print(f"Weighted F1: {f1_score(y_test, y_pred, average='weighted'):.4f}")

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(
    y_test,
    y_pred,
    labels=labels,
    digits=4,
    zero_division=0
))

matrix = confusion_matrix(y_test, y_pred, labels=labels)

print("===== CONFUSION MATRIX =====")
print("Label order:", labels)
print(matrix)

# Save evaluation outputs
results_dir = ROOT / "results"
results_dir.mkdir(exist_ok=True)

pd.DataFrame({
    "text": X_test,
    "actual_sentiment": y_test,
    "predicted_sentiment": y_pred
}).to_csv(
    results_dir / "app_sentiment_test_predictions.csv",
    index=False
)

pd.DataFrame(
    classification_report(
        y_test,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0
    )
).transpose().to_csv(
    results_dir / "app_sentiment_classification_report.csv"
)

pd.DataFrame(
    matrix,
    index=labels,
    columns=labels
).to_csv(
    results_dir / "app_sentiment_confusion_matrix.csv"
)

print("\nApp sentiment evaluation files saved successfully.")
