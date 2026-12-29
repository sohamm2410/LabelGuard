import os
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from feature_extraction import extract_mfcc


# --------------------------------
# 1. PROJECT PATHS
# --------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

METADATA_PATH = ROOT_DIR / "data/raw/ESC-50/meta/esc50.csv"

AUDIO_PATH = ROOT_DIR / "data/processed/ESC-50/audio"

MODEL_DIR = ROOT_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)


# --------------------------------
# 2. LOAD DATASET METADATA
# --------------------------------

df = pd.read_csv(METADATA_PATH)

print("Total recordings:", len(df))


# --------------------------------
# 3. EXTRACT MFCC FEATURES
# --------------------------------

features = []
labels = []
folds = []

for index, row in df.iterrows():

    file_path = AUDIO_PATH / row["filename"]

    mfcc_features = extract_mfcc(str(file_path))

    features.append(mfcc_features)

    labels.append(row["category"])

    folds.append(row["fold"])

    if (index + 1) % 200 == 0:
        print(f"Processed {index + 1} recordings")


X = np.array(features)
y = np.array(labels)
folds = np.array(folds)

print("\nFeature matrix shape:", X.shape)


# --------------------------------
# 4. TRAIN-TEST SPLIT
# --------------------------------

train_mask = folds != 5
test_mask = folds == 5

X_train = X[train_mask]
X_test = X[test_mask]

y_train = y[train_mask]
y_test = y[test_mask]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# --------------------------------
# 5. TRAIN RANDOM FOREST
# --------------------------------

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

print("\nTraining model...")

model.fit(X_train, y_train)


# --------------------------------
# 6. MAKE PREDICTIONS
# --------------------------------

y_pred = model.predict(X_test)


# --------------------------------
# 7. EVALUATE MODEL
# --------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, average="macro", zero_division=0
)

recall = recall_score(
    y_test, y_pred, average="macro", zero_division=0
)

f1 = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)


print("\n------ MODEL RESULTS ------")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))


# --------------------------------
# 8. CLASSIFICATION REPORT
# --------------------------------

report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# --------------------------------
# 9. SAVE CONFUSION MATRIX
# --------------------------------

classes = sorted(df["category"].unique())

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=classes
)

cm_df = pd.DataFrame(
    cm,
    index=classes,
    columns=classes
)

cm_df.to_csv(
    MODEL_DIR / "confusion_matrix.csv"
)


# --------------------------------
# 10. SAVE MODEL
# --------------------------------

joblib.dump(
    model,
    MODEL_DIR / "labelguard_rf.joblib",
    compress=3
)


# --------------------------------
# 11. SAVE METRICS
# --------------------------------

metrics = {
    "model": "Random Forest",
    "noise_level": 0,
    "test_fold": 5,
    "accuracy": float(accuracy),
    "precision_macro": float(precision),
    "recall_macro": float(recall),
    "f1_macro": float(f1)
}

with open(
    MODEL_DIR / "baseline_metrics.json",
    "w"
) as file:

    json.dump(metrics, file, indent=4)


print("\nModel and evaluation results saved successfully!")