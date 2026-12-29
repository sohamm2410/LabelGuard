import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import sys

from pathlib import Path
import plotly.express as px
import tempfile
import os


# ----------------------------------
# 1. PROJECT PATHS
# ----------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "src"))

from feature_extraction import extract_mfcc


MODEL_PATH = ROOT_DIR / "models/labelguard_rf.joblib"

METRICS_PATH = ROOT_DIR / "models/baseline_metrics.json"

NOISE_PATH = ROOT_DIR / "experiments/noise_results.csv"

SUSPICIOUS_PATH = ROOT_DIR / "reports/suspicious_labels.csv"


# ----------------------------------
# 2. PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="LabelGuard",
    page_icon="🔊",
    layout="wide"
)


# ----------------------------------
# 3. LOAD MODEL AND DATA
# ----------------------------------

@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():

    with open(METRICS_PATH, "r") as file:
        return json.load(file)


@st.cache_data
def load_noise_results():

    return pd.read_csv(NOISE_PATH)


@st.cache_data
def load_suspicious_data():

    if SUSPICIOUS_PATH.exists():
        return pd.read_csv(SUSPICIOUS_PATH)

    return pd.DataFrame()


model = load_model()

metrics = load_metrics()

noise_df = load_noise_results()

suspicious_df = load_suspicious_data()


# ----------------------------------
# 4. SIDEBAR
# ----------------------------------

st.sidebar.title("🔊 LabelGuard")

st.sidebar.write(
    "Investigating the Impact of Label Noise "
    "on Environmental Sound Classification"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Audio Classification",
        "Noise Experiments",
        "Suspicious Labels",
        "Model Performance"
    ]
)


# ----------------------------------
# 5. OVERVIEW
# ----------------------------------

if page == "Overview":

    st.title("🔊 LabelGuard Dashboard")

    st.subheader(
        "Understanding the Impact of Label Noise "
        "on Environmental Sound Classification"
    )

    st.write(
        "LabelGuard is an applied machine-learning "
        "project that investigates how incorrect "
        "training labels affect environmental sound "
        "classification performance."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Recordings", "2,000")

    col2.metric("Sound Categories", "50")

    col3.metric("Baseline Accuracy",
                f"{metrics['accuracy'] * 100:.2f}%")

    st.divider()

    st.subheader("Project Workflow")

    st.markdown("""
    1. Environmental audio dataset exploration.
    2. Audio preprocessing.
    3. MFCC feature extraction.
    4. Random Forest model training.
    5. Synthetic label-noise injection.
    6. Model performance evaluation.
    7. Potential label error detection.
    """)

    st.info(
        "The application uses the ESC-50 environmental "
        "sound dataset."
    )


# ----------------------------------
# 6. AUDIO CLASSIFICATION
# ----------------------------------

elif page == "Audio Classification":

    st.title("🎧 Environmental Audio Classification")

    st.write(
        "Upload a WAV recording to predict its "
        "environmental sound category."
    )

    uploaded_file = st.file_uploader(
        "Upload WAV Audio",
        type=["wav"]
    )

    if uploaded_file is not None:

        st.audio(
            uploaded_file.getvalue(),
            format="audio/wav"
        )

        if st.button("Classify Audio"):

            temp_path = None

            try:

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".wav"
                ) as temp_file:

                    temp_file.write(
                        uploaded_file.getvalue()
                    )

                    temp_path = temp_file.name

                features = extract_mfcc(temp_path)

                features = np.array(features).reshape(1, -1)

                prediction = model.predict(features)[0]

                probabilities = model.predict_proba(
                    features
                )[0]

                classes = model.classes_

                confidence = np.max(probabilities)

                st.success(
                    f"Predicted Sound: {prediction}"
                )

                st.metric(
                    "Prediction Confidence",
                    f"{confidence * 100:.2f}%"
                )

                probability_df = pd.DataFrame({
                    "Category": classes,
                    "Probability": probabilities
                }).sort_values(
                    "Probability",
                    ascending=False
                ).head(5)

                st.subheader("Top 5 Predictions")

                fig = px.bar(
                    probability_df,
                    x="Probability",
                    y="Category",
                    orientation="h",
                    title="Prediction Probabilities"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.caption(
                    "Confidence is the model's predicted "
                    "probability, not a guarantee that "
                    "the classification is correct."
                )

            except Exception as error:

                st.error(f"Classification failed: {error}")

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)


# ----------------------------------
# 7. NOISE EXPERIMENTS
# ----------------------------------

elif page == "Noise Experiments":

    st.title("📊 Label Noise Experiments")

    st.write(
        "Explore how synthetic label corruption "
        "affects model performance."
    )

    st.dataframe(
        noise_df,
        use_container_width=True
    )

    selected_metric = st.selectbox(
        "Select evaluation metric",
        [
            "accuracy",
            "precision",
            "recall",
            "f1_score"
        ]
    )

    fig = px.line(
        noise_df,
        x="noise_percentage",
        y=selected_metric,
        markers=True,
        title=f"{selected_metric.title()} vs Label Noise"
    )

    fig.update_layout(
        yaxis_range=[0, 1],
        xaxis_title="Label Noise (%)",
        yaxis_title="Score"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ----------------------------------
# 8. SUSPICIOUS LABELS
# ----------------------------------

elif page == "Suspicious Labels":

    st.title("🔍 Potentially Mislabeled Recordings")

    st.write(
        "These recordings have model predictions "
        "that disagree with their existing labels."
    )

    if not suspicious_df.empty:

        st.metric(
            "Potentially Suspicious Recordings",
            len(suspicious_df)
        )

        st.dataframe(
            suspicious_df,
            use_container_width=True
        )

        st.warning(
            "Model disagreement does not prove a label "
            "is incorrect. Manual verification is required."
        )

        csv = suspicious_df.to_csv(index=False)

        st.download_button(
            "Download Review CSV",
            csv,
            "suspicious_labels.csv",
            "text/csv"
        )

    else:

        st.info("No suspicious recordings available.")


# ----------------------------------
# 9. MODEL PERFORMANCE
# ----------------------------------

elif page == "Model Performance":

    st.title("📈 Baseline Model Performance")

    col1, col2 = st.columns(2)

    col1.metric(
        "Accuracy",
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    col2.metric(
        "F1 Score",
        f"{metrics['f1_macro'] * 100:.2f}%"
    )

    col3, col4 = st.columns(2)

    col3.metric(
        "Precision",
        f"{metrics['precision_macro'] * 100:.2f}%"
    )

    col4.metric(
        "Recall",
        f"{metrics['recall_macro'] * 100:.2f}%"
    )

    st.subheader("Model Information")

    st.write("Model:", metrics["model"])

    st.write("Testing Fold:", metrics["test_fold"])

    st.write("Training label noise:", "0%")

    st.info(
        "These metrics represent the clean-label "
        "baseline experiment."
    )


# ----------------------------------
# 10. FOOTER
# ----------------------------------

st.divider()

st.caption(
    "LabelGuard | Environmental Sound Classification "
    "and Label Noise Research"
)