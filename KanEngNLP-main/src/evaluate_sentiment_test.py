
from pathlib import Path
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# Find the main project directory
ROOT = Path(__file__).resolve().parent.parent

# Load the saved model and test dataset
model = joblib.load(ROOT / "models" / "combined_word_char_tfidf.joblib")

test_df = pd.read_csv(
    ROOT / "data" / "processed" / "deduplicated" / "test_deduplicated.csv"
)

X_test = test_df["text"].fillna("").astype(str)
y_test = test_df["sentiment"]

# Generate predictions using the raw classifier
y_pred = model.predict(X_test)

labels = ["negative", "positive", "mixed"]

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")
weighted_f1 = f1_score(y_test, y_pred, average="weighted")

print("\n===== SENTIMENT MODEL TEST EVALUATION =====")
print("Total test samples:", len(test_df))
print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Macro F1-score: {macro_f1:.4f}")
print(f"Weighted F1-score: {weighted_f1:.4f}")

print("\n===== CLASSIFICATION REPORT =====")
report = classification_report(
    y_test,
    y_pred,
    labels=labels,
    digits=4,
    zero_division=0
)
print(report)

print("===== CONFUSION MATRIX =====")
matrix = confusion_matrix(y_test, y_pred, labels=labels)
print("Label order:", labels)
print(matrix)

# Save results
results_dir = ROOT / "results"
results_dir.mkdir(exist_ok=True)

pd.DataFrame({
    "actual_sentiment": y_test,
    "predicted_sentiment": y_pred
}).to_csv(results_dir / "sentiment_test_predictions.csv", index=False)

report_dict = classification_report(
    y_test,
    y_pred,
    labels=labels,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report_dict).transpose().to_csv(
    results_dir / "sentiment_test_classification_report.csv"
)

pd.DataFrame(
    matrix,
    index=labels,
    columns=labels
).to_csv(results_dir / "sentiment_test_confusion_matrix.csv")

print("\nEvaluation files saved in the results folder.")
