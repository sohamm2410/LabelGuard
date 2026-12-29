import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

RESULTS_PATH = ROOT_DIR / "experiments/noise_results.csv"

REPORT_PATH = ROOT_DIR / "reports"

REPORT_PATH.mkdir(exist_ok=True)

# Load results
df = pd.read_csv(RESULTS_PATH)

print("Experiment Results:")
print(df)

# 1. Accuracy comparison
plt.figure(figsize=(9, 5))

sns.lineplot(
    data=df,
    x="noise_percentage",
    y="accuracy",
    marker="o",
    linewidth=2
)

plt.title("Impact of Label Noise on Model Accuracy")
plt.xlabel("Label Noise (%)")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.grid(True)

plt.savefig(
    REPORT_PATH / "accuracy_vs_noise.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# 2. Compare all evaluation metrics
plt.figure(figsize=(10, 6))

for metric in ["accuracy", "precision", "recall", "f1_score"]:

    plt.plot(
        df["noise_percentage"],
        df[metric],
        marker="o",
        label=metric.capitalize()
    )

plt.title("Model Performance Under Different Noise Levels")
plt.xlabel("Label Noise (%)")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.legend()
plt.grid(True)

plt.savefig(
    REPORT_PATH / "performance_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Graphs saved successfully!")