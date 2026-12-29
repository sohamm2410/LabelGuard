import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_val_predict

from feature_extraction import extract_mfcc


ROOT_DIR = Path(__file__).resolve().parent.parent

METADATA_PATH = ROOT_DIR / "data/raw/ESC-50/meta/esc50.csv"

AUDIO_PATH = ROOT_DIR / "data/processed/ESC-50/audio"

OUTPUT_PATH = ROOT_DIR / "reports/suspicious_labels.csv"


# Load metadata
df = pd.read_csv(METADATA_PATH)

X = []
y = []

print("Extracting features...")

for index, row in df.iterrows():

    path = AUDIO_PATH / row["filename"]

    features = extract_mfcc(str(path))

    X.append(features)
    y.append(row["category"])

X = np.array(X)
y = np.array(y)


# Out-of-fold predictions
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("Generating out-of-fold predictions...")

probabilities = cross_val_predict(
    model,
    X,
    y,
    cv=cv,
    method="predict_proba",
    n_jobs=1
)

classes = model.fit(X, y).classes_

predicted_indices = np.argmax(probabilities, axis=1)

predicted_labels = classes[predicted_indices]

confidence = np.max(probabilities, axis=1)

results = df[["filename", "category", "fold"]].copy()

results["predicted_label"] = predicted_labels

results["confidence"] = confidence

results["label_disagreement"] = (
    results["category"] != results["predicted_label"]
)




print("\n--- Detection Diagnostics ---")

print("Total recordings:", len(results))

print(
    "Total disagreements:",
    results["label_disagreement"].sum()
)

print(
    "Disagreements with confidence >= 60%:",
    (
        results["label_disagreement"] &
        (results["confidence"] >= 0.60)
    ).sum()
)

print(
    "Maximum disagreement confidence:",
    results.loc[
        results["label_disagreement"],
        "confidence"
    ].max()
)








suspicious = results[
    results["label_disagreement"]
].copy()

suspicious = suspicious.sort_values(
    "confidence",
    ascending=False
)

OUTPUT_PATH.parent.mkdir(exist_ok=True)

suspicious.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nPotentially suspicious samples:")
print(len(suspicious))

print("Saved to:", OUTPUT_PATH)