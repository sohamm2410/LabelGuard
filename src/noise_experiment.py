import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from feature_extraction import extract_mfcc


# 1. PROJECT PATHS

ROOT_DIR = Path(__file__).resolve().parent.parent

METADATA_PATH = ROOT_DIR / "data/raw/ESC-50/meta/esc50.csv"

AUDIO_PATH = ROOT_DIR / "data/processed/ESC-50/audio"

RESULTS_PATH = ROOT_DIR / "experiments/noise_results.csv"


# 2. LOAD METADATA

df = pd.read_csv(METADATA_PATH)

classes = np.array(sorted(df["category"].unique()))

print("Extracting audio features...")


# 3. EXTRACT FEATURES

X = []
y = []
folds = []

for index, row in df.iterrows():

    file_path = AUDIO_PATH / row["filename"]

    features = extract_mfcc(str(file_path))

    X.append(features)
    y.append(row["category"])
    folds.append(row["fold"])

    if (index + 1) % 200 == 0:
        print(f"Processed {index + 1}/2000")


X = np.array(X)
y = np.array(y)
folds = np.array(folds)


# 4. TRAIN-TEST SPLIT

train_mask = folds != 5
test_mask = folds == 5

X_train = X[train_mask]
X_test = X[test_mask]

y_train = y[train_mask]
y_test = y[test_mask]


# 5. FUNCTION TO INJECT LABEL NOISE

def inject_noise(labels, noise_level, seed=42):

    rng = np.random.default_rng(seed)

    noisy_labels = labels.copy()

    number_to_change = int(
        len(labels) * noise_level
    )

    selected_indices = rng.choice(
        len(labels),
        size=number_to_change,
        replace=False
    )

    for index in selected_indices:

        possible_labels = classes[
            classes != noisy_labels[index]
        ]

        noisy_labels[index] = rng.choice(
            possible_labels
        )

    return noisy_labels


# 6. RUN EXPERIMENTS

noise_levels = [0, 10, 20, 30, 40]

results = []

for noise in noise_levels:

    print(f"\nRunning experiment: {noise}% noise")

    noisy_y_train = inject_noise(
        y_train,
        noise / 100,
        seed=42
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )

    model.fit(X_train, noisy_y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test, predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    results.append({
        "noise_percentage": noise,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))


# 7. SAVE RESULTS

results_df = pd.DataFrame(results)

RESULTS_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    RESULTS_PATH,
    index=False
)

print("\nFinal experiment results:")
print(results_df)

print("\nResults saved to:", RESULTS_PATH)