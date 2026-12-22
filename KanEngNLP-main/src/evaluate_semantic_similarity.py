
from pathlib import Path

import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Project paths
ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = ROOT / "src" / "semantic_evaluation_dataset.csv"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)

# Load evaluation dataset
df = pd.read_csv(DATASET_PATH)

required_columns = [
    "sentence1",
    "sentence2",
    "human_similarity"
]

if not all(column in df.columns for column in required_columns):
    raise ValueError("Dataset is missing one or more required columns.")

if df[required_columns].isnull().any().any():
    raise ValueError("Dataset contains empty values.")

# Load the same model used by the application
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

print("Loading semantic similarity model...")
model = SentenceTransformer(MODEL_NAME)

# Generate normalized sentence embeddings
sentences1 = df["sentence1"].astype(str).tolist()
sentences2 = df["sentence2"].astype(str).tolist()

embeddings1 = model.encode(
    sentences1,
    normalize_embeddings=True,
    show_progress_bar=True
)

embeddings2 = model.encode(
    sentences2,
    normalize_embeddings=True,
    show_progress_bar=True
)

# Calculate cosine similarity for each corresponding pair
similarity_scores = [
    cosine_similarity(
        embeddings1[i].reshape(1, -1),
        embeddings2[i].reshape(1, -1)
    )[0][0]
    for i in range(len(df))
]

df["model_similarity"] = similarity_scores

# Calculate correlation with human ratings
pearson_result = pearsonr(
    df["human_similarity"],
    df["model_similarity"]
)

spearman_result = spearmanr(
    df["human_similarity"],
    df["model_similarity"]
)

pearson_value = float(pearson_result.statistic)
spearman_value = float(spearman_result.statistic)

# Display results
print("\n===== SEMANTIC SIMILARITY EVALUATION =====")
print("Total sentence pairs:", len(df))

print("\nPearson correlation:", round(pearson_value, 4))
print("Pearson p-value:", round(float(pearson_result.pvalue), 4))

print("\nSpearman correlation:", round(spearman_value, 4))
print("Spearman p-value:", round(float(spearman_result.pvalue), 4))

print("\n===== INDIVIDUAL PAIR RESULTS =====")

for _, row in df.iterrows():
    print("\nSentence 1:", row["sentence1"])
    print("Sentence 2:", row["sentence2"])
    print("Human rating:", row["human_similarity"])
    print("Model similarity:", round(row["model_similarity"], 4))

# Save individual predictions
output_path = RESULTS_DIR / "semantic_evaluation_predictions.csv"
df.to_csv(output_path, index=False)

# Save summary metrics
summary = pd.DataFrame([{
    "number_of_pairs": len(df),
    "pearson_correlation": pearson_value,
    "pearson_p_value": float(pearson_result.pvalue),
    "spearman_correlation": spearman_value,
    "spearman_p_value": float(spearman_result.pvalue)
}])

summary.to_csv(
    RESULTS_DIR / "semantic_evaluation_metrics.csv",
    index=False
)

print("\nEvaluation completed successfully.")
print("Prediction results saved to:", output_path)
print("Summary metrics saved to: results/semantic_evaluation_metrics.csv")
