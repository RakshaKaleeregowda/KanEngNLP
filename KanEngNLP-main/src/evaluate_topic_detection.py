
from pathlib import Path
import sys
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# Make src importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from topic_detector import detect_topic

# Load dataset
DATASET_PATH = ROOT / "src" / "topic_evaluation_dataset.csv"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATASET_PATH)

if df[["text", "expected_topic"]].isnull().any().any():
    raise ValueError("Dataset contains empty values.")

# Run actual topic detector
df["predicted_topic"] = df["text"].apply(detect_topic)

labels = [
    "movies_entertainment",
    "food_drinks",
    "technology",
    "education",
    "weather",
    "sports",
    "other/unknown"
]

y_true = df["expected_topic"]
y_pred = df["predicted_topic"]

# Calculate metrics
accuracy = accuracy_score(y_true, y_pred)
macro_f1 = f1_score(
    y_true, y_pred,
    labels=labels,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_true, y_pred,
    labels=labels,
    average="weighted",
    zero_division=0
)

print("\n===== TOPIC DETECTION EVALUATION =====")
print("Total test samples:", len(df))
print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Macro F1-score: {macro_f1:.4f}")
print(f"Weighted F1-score: {weighted_f1:.4f}")

print("\n===== CLASSIFICATION REPORT =====")
report = classification_report(
    y_true,
    y_pred,
    labels=labels,
    target_names=labels,
    digits=4,
    zero_division=0
)
print(report)

# Confusion matrix
matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=labels
)

print("===== CONFUSION MATRIX =====")
print("Label order:", labels)
print(matrix)

# Save individual predictions
df.to_csv(
    RESULTS_DIR / "topic_test_predictions.csv",
    index=False
)

# Save classification report
report_dict = classification_report(
    y_true,
    y_pred,
    labels=labels,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report_dict).transpose().to_csv(
    RESULTS_DIR / "topic_classification_report.csv"
)

# Save confusion matrix
pd.DataFrame(
    matrix,
    index=labels,
    columns=labels
).to_csv(
    RESULTS_DIR / "topic_confusion_matrix.csv"
)

# Save summary metrics
pd.DataFrame([{
    "total_samples": len(df),
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "weighted_f1": weighted_f1
}]).to_csv(
    RESULTS_DIR / "topic_evaluation_metrics.csv",
    index=False
)

print("\nEvaluation completed successfully.")
print("Results saved in the results folder.")
