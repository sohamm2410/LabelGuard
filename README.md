# LabelGuard
### Investigating the Impact of Label Noise on Environmental Sound Classification

LabelGuard is an applied machine learning project that investigates how incorrect training annotations affect environmental sound classification.

The project uses the ESC-50 environmental sound dataset to establish a clean-label baseline, introduce controlled levels of synthetic label noise, and evaluate the resulting changes in classification performance. It also explores model-based identification of recordings whose predicted labels disagree with their existing annotations.

The project combines audio preprocessing, feature engineering, supervised learning, experimental evaluation and an interactive Streamlit application.

**Project Repository:** [GitHub – LabelGuard](https://github.com/sohamm2410/LabelGuard.git)

**Application:** [LabelGuard – Streamlit](https://labelguardml.streamlit.app/)

---

## 1. Research Motivation

Machine learning models depend heavily on the quality of their training data. In supervised learning, incorrect labels can introduce misleading information into the training process and affect the model's ability to generalize.

This issue is particularly relevant to environmental sound classification, where recordings may contain overlapping sounds, background noise and acoustically similar events.

For example, a recording of rainfall incorrectly annotated as running water can teach a classifier the wrong association between audio characteristics and sound categories.

LabelGuard investigates this problem through controlled experiments rather than assuming that all training annotations are correct.

### Research Questions

- How does increasing label noise affect classification performance?
- How do accuracy, precision, recall and F1-score change under different noise levels?
- Can model predictions help identify recordings that may have incorrect annotations?
- How useful is a conventional machine learning classifier for environmental sound recognition?

---

## 2. Dataset

The project uses the [ESC-50 dataset](https://github.com/karolpiczak/ESC-50), a labelled collection of environmental sound recordings.

| Dataset characteristic | Description |
|---|---|
| Total recordings | 2,000 |
| Sound categories | 50 |
| Recordings per category | 40 |
| Recording duration | 5 seconds |
| Original sample rate | 44,100 Hz |
| Audio format | WAV |
| Audio channels | Mono |
| Dataset split | 5 predefined folds |

The dataset provides metadata containing filenames, category labels, target identifiers and fold assignments.

The original metadata and audio recordings are preserved separately from the processed data.

**Dataset attribution:** ESC-50 by Karol J. Piczak. Refer to the original dataset repository for licensing and usage conditions. The dataset is distributed under a Creative Commons Attribution-NonCommercial licence.

---

## 3. Technical Approach

The project follows a structured audio classification and evaluation pipeline.

### 3.1 Audio Preprocessing

The original recordings are processed before feature extraction.

The preprocessing pipeline includes:

- Audio file loading.
- Mono channel conversion where required.
- Resampling from 44,100 Hz to 22,050 Hz.
- Peak amplitude normalization.
- Duration standardization to five seconds.
- Saving processed recordings in WAV format using PCM 16-bit encoding.

Original recordings remain unchanged.

### 3.2 Feature Extraction

The project uses Mel-Frequency Cepstral Coefficients (MFCCs) to represent important characteristics of environmental audio.

Twenty MFCC coefficients are calculated for each recording.

For every coefficient, two statistical measurements are extracted:

- Mean
- Standard deviation

This produces a feature vector containing 40 numerical features per recording.

The resulting feature matrix is used as input to the classification model.

### 3.3 Classification Model

A Random Forest classifier is used as the initial classification model.

The model is trained using the extracted MFCC features and the original ESC-50 category labels.

The current baseline configuration uses:

| Parameter | Value |
|---|---|
| Algorithm | Random Forest |
| Number of estimators | 200 |
| Random state | 42 |
| Class weighting | Balanced |
| Feature dimensions | 40 |
| Number of classes | 50 |

The model is evaluated using the dataset's predefined folds.

- Training set: Folds 1–4
- Testing set: Fold 5
- Training recordings: 1,600
- Testing recordings: 400

This keeps the evaluation split consistent across the baseline and label-noise experiments.

---

## 4. Label Noise Experiments

The central experiment investigates the effect of incorrect training annotations on model performance.

Synthetic label noise is introduced by randomly selecting a proportion of training samples and replacing their labels with different categories.

The following noise levels are evaluated:

| Experiment | Training label noise |
|---|---:|
| Baseline | 0% |
| Experiment 1 | 10% |
| Experiment 2 | 20% |
| Experiment 3 | 30% |
| Experiment 4 | 40% |

The experiments follow these rules:

1. Noise is introduced only into training labels.
2. Test labels remain unchanged.
3. Original ESC-50 metadata is never overwritten.
4. The same train-test partition is used across experiments.
5. A fixed random seed is used for reproducibility.

Each experiment trains a separate Random Forest classifier and evaluates it against the unchanged test set.

The results are saved in:

`experiments/noise_results.csv`

---

## 5. Evaluation

The classification models are evaluated using four standard metrics.

| Metric | Purpose |
|---|---|
| Accuracy | Measures the proportion of correctly classified recordings |
| Precision | Measures the correctness of positive class predictions |
| Recall | Measures how many actual class instances are identified |
| F1-score | Combines precision and recall |

Macro-averaging is used for precision, recall and F1-score so that each of the 50 categories contributes equally to the reported metric.

### Baseline Results

The initial clean-label Random Forest experiment produced the following results:

| Metric | Result |
|---|---:|
| Accuracy | 46.50% |
| Macro Precision | 47.19% |
| Macro Recall | 46.50% |
| Macro F1-score | 43.32% |

**Evaluation configuration:** Training on folds 1–4 and testing on fold 5, with original labels.

These values represent the initial baseline and are not claims of optimal model performance.

The results provide a reference point for comparing the model's behaviour under synthetic label corruption.

---

## 6. Potentially Incorrect Label Identification

LabelGuard includes an experimental module for identifying recordings that may require annotation review.

The detection process compares existing dataset labels with model predictions.

For this analysis, out-of-fold predictions are generated using stratified five-fold cross-validation. Each recording receives a prediction from a model that did not train on that particular recording.

Recordings are flagged when:

- The predicted category differs from the existing category.
- The model's prediction confidence meets the selected review threshold.

The resulting review file is:

`reports/suspicious_labels.csv`

The output includes:

- Filename
- Original category
- Predicted category
- Fold
- Prediction confidence
- Label disagreement indicator

These recordings are considered candidates for manual inspection.

A disagreement does not establish that an annotation is incorrect. The model itself may be wrong, and its predictions must not automatically replace the original labels.

---

## 7. Interactive Application

LabelGuard includes a Streamlit application that brings the experimental components together.

The application provides the following sections:

### Overview
Displays the research objective, dataset information, classification workflow and baseline accuracy.

### Audio Classification
Allows users to upload WAV recordings and obtain predicted environmental sound categories with class probability estimates.

### Noise Experiments
Displays experimental results and visual comparisons across different levels of synthetic label noise.

### Suspicious Labels
Provides access to recordings flagged for potential annotation review, including a downloadable CSV file.

### Model Performance
Displays the clean-label baseline metrics and model information.

**Application:** [Open LabelGuard](https://modelslabguard.streamlit.app/)

The classifier currently supports the 50 categories represented in ESC-50. Predictions on recordings from different environments or recording devices may be less reliable because of differences in acoustic conditions.

---

## 8. Technology Stack

| Area | Technologies |
|---|---|
| Programming language | Python |
| Data processing | NumPy, Pandas |
| Audio processing | Librosa, SoundFile |
| Feature extraction | MFCC |
| Machine learning | Scikit-learn |
| Model persistence | Joblib |
| Visualization | Matplotlib, Seaborn, Plotly |
| Application | Streamlit |
| Development environment | Visual Studio Code |
| Version control | Git and GitHub |

---

## 9. Repository Structure

```text
LabelGuard/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   │   └── ESC-50/
│   │       ├── audio/
│   │       └── meta/
│   │
│   └── processed/
│       └── ESC-50/
│           └── audio/
│
├── experiments/
│   └── noise_results.csv
│
├── models/
│   ├── labelguard_rf.joblib
│   ├── baseline_metrics.json
│   └── confusion_matrix.csv
│
├── notebooks/
│   ├── 02_digital_audio_fundamentals.ipynb
│   ├── 03_dataset_exploration.ipynb
│   └── 04_audio_preprocessing.ipynb
│
├── reports/
│   ├── accuracy_vs_noise.png
│   ├── performance_comparison.png
│   └── suspicious_labels.csv
│
├── src/
│   ├── __init__.py
│   ├── feature_extraction.py
│   ├── train_model.py
│   ├── noise_experiment.py
│   ├── detect_suspicious_labels.py
│   └── visualize_results.py
│
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

The raw and processed audio directories are maintained locally and excluded from version control to avoid committing large dataset files.

---

## 10. Installation and Setup

### Prerequisites

- Python 3.13
- Git
- pip
- Visual Studio Code or another Python development environment

### Clone the repository

```bash
git clone https://github.com/sohamm2410/LabelGuard.git

cd LabelGuard
```

### Create a virtual environment

Windows:

```bash
python -m venv .venv

.venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Dataset setup

Download the ESC-50 dataset from its original repository:

https://github.com/karolpiczak/ESC-50

Place the dataset files in the following locations:

```text
data/raw/ESC-50/audio/
data/raw/ESC-50/meta/esc50.csv
```

Run the preprocessing notebook to generate the processed audio files.

The processed recordings should be available at:

```text
data/processed/ESC-50/audio/
```

### Run the application

From the project root directory:

```bash
streamlit run app/streamlit_app.py
```

The application will be available locally at:

`http://localhost:8501`

---

## 11. Experimental Reproducibility

Reproducibility is an important consideration throughout the project.

The implementation uses:

- A fixed random seed for model training.
- A fixed random seed for synthetic label corruption.
- ESC-50 predefined folds for baseline evaluation.
- Consistent feature extraction settings.
- Separate original and processed audio directories.
- Unmodified original dataset labels.

Experiment outputs are stored separately from the source dataset to preserve the original annotations and allow comparisons between runs.

---

## 12. Current Limitations

The current implementation has several limitations that define the scope of future development.

**Feature representation:** The classifier currently uses statistical summaries of MFCC features. More detailed temporal and spectral representations may capture additional information.

**Model generalization:** Performance on recordings from mobile phones or different acoustic environments may differ from performance on ESC-50.

**Closed-set classification:** The model predicts one of its 50 trained categories. It is not yet a fully validated open-set sound recognition system.

**Label verification:** Model disagreement identifies recordings for review but does not confirm that their original annotations are incorrect.

**Model architecture:** The current implementation uses Random Forest as its primary classifier. Deep learning approaches have not yet been established as part of the evaluated baseline.

These limitations are important when interpreting the current experimental results.

---

## 13. Future Work

Potential extensions include:

- Comparing Random Forest with XGBoost and CNN-based classifiers.
- Incorporating MFCC delta and delta-delta features.
- Exploring Mel spectrogram-based representations.
- Applying audio augmentation to improve robustness.
- Evaluating models on independent environmental audio recordings.
- Developing more reliable out-of-distribution detection.
- Investigating automated label-cleaning approaches.
- Comparing model performance across different noise distributions.

These extensions can help establish a more comprehensive understanding of label quality and model reliability in environmental sound classification.

---

## 14. Author

**Soham Bajad**

BE – Information Technology

Interested in Machine Learning, Data Science and applied AI research.

GitHub: [sohamm2410](https://github.com/sohamm2410)

---

## Acknowledgements

This project uses the ESC-50 dataset developed by Karol J. Piczak.

Dataset reference:

Piczak, K. J. (2015). *ESC: Dataset for Environmental Sound Classification.* Proceedings of the 23rd ACM International Conference on Multimedia.

Original dataset: https://github.com/karolpiczak/ESC-50

---

*LabelGuard is an academic and experimental project developed to study the relationship between annotation quality and environmental sound classification performance.*