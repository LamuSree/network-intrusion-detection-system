
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from io import BytesIO

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="NetGuard | Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


BASE_DIR = Path(__file__).resolve().parent

# Multiclass model
MODEL_PATH = (
    BASE_DIR / "models" / "intrusion_balanced_rf_model.pkl"
)

# Multiclass evaluation results
RESULTS_PATH = (
    BASE_DIR / "results" / "multiclass_results.json"
)


# NSL-KDD dataset columns
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty"
]

FEATURE_COLUMNS = COLUMNS[:41]



# --------------------------------------------------
# 2. HIGH-CONTRAST CYBERSECURITY THEME
# --------------------------------------------------

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #071426;
    color: #F8FAFC;
}

/* Main content text */
.stApp p,
.stApp label,
.stApp span,
.stApp li,
.stApp div {
    color: #E2E8F0;
}

/* Main headings */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

/* Sidebar background */
section[data-testid="stSidebar"] {
    background-color: #10243A !important;
    border-right: 1px solid #38BDF8;
}

/* Sidebar all text */
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] div,
section[data-testid="stSidebar"] li {
    color: #FFFFFF !important;
    font-size: 15px !important;
}

/* Sidebar headings */
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #38BDF8 !important;
    font-weight: 800 !important;
}

/* Navigation radio buttons */
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background-color: #183650;
    border-radius: 8px;
    padding: 8px;
    margin-bottom: 5px;
    color: #FFFFFF !important;
}

/* Sidebar radio button text */
section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: #FFFFFF !important;
    font-size: 15px !important;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #102D49, #164568);
    border: 1px solid #38BDF8;
    border-radius: 14px;
    padding: 20px;
    min-height: 125px;
}

.metric-label {
    color: #CBD5E1 !important;
    font-size: 14px;
}

.metric-value {
    color: #38BDF8 !important;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-note {
    color: #CBD5E1 !important;
    font-size: 12px;
}

/* Dashboard title */
.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #38BDF8 !important;
    margin-bottom: 0;
}

.sub-title {
    color: #CBD5E1 !important;
    font-size: 15px;
    margin-bottom: 25px;
}

/* File uploader */
div[data-testid="stFileUploader"] {
    background-color: #102D49;
    border: 1px dashed #38BDF8;
    border-radius: 12px;
    padding: 12px;
}

/* Buttons */
div.stButton > button {
    background-color: #0284C7;
    color: #FFFFFF !important;
    border: none;
    border-radius: 8px;
    font-weight: 700;
    padding: 10px 18px;
}

div.stButton > button:hover {
    background-color: #0369A1;
    color: #FFFFFF !important;
}

/* Data tables */
div[data-testid="stDataFrame"] {
    border: 1px solid #38BDF8;
    border-radius: 10px;
}

/* Status information */
.status-box {
    background-color: #102D49;
    border-left: 4px solid #38BDF8;
    padding: 14px;
    border-radius: 8px;
    margin: 10px 0;
}

/* Info text */
.small-info {
    color: #CBD5E1 !important;
    font-size: 13px;
}

/* Dividers */
hr {
    border-color: #31516D !important;
}

/* ---------- IMPROVED ALERT MESSAGES ---------- */

div[data-testid="stAlert"] {
    border-radius: 12px !important;
    border: 1px solid #38BDF8 !important;
    background-color: #16334D !important;
}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span {
    color: #FFFFFF !important;
    font-size: 15px !important;
    font-weight: 600 !important;
}

/* ---------- FILE UPLOADER ---------- */

div[data-testid="stFileUploader"] {
    background: linear-gradient(135deg, #102D49, #173D5B) !important;
    border: 2px dashed #38BDF8 !important;
    border-radius: 15px !important;
    padding: 20px !important;
}

div[data-testid="stFileUploader"] label,
div[data-testid="stFileUploader"] p,
div[data-testid="stFileUploader"] span,
div[data-testid="stFileUploader"] small {
    color: #FFFFFF !important;
    font-size: 14px !important;
}

/* Upload button */
div[data-testid="stFileUploader"] button {
    background-color: #0284C7 !important;
    color: #FFFFFF !important;
    border: none !important;
    font-weight: bold !important;
}

/* ---------- INPUT FIELDS ---------- */

.stSelectbox label,
.stMultiSelect label {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* ---------- GENERAL SPACING ---------- */

.block-container {
    padding-top: 2rem !important;
    padding-bottom: 2rem !important;
}

/* ---------- TABLE HEADERS ---------- */

div[data-testid="stDataFrame"] th {
    background-color: #164568 !important;
    color: #FFFFFF !important;
}

/* ---------- FOOTER ---------- */

.small-info {
    color: #CBD5E1 !important;
}

/* ---------- FIX INFO BOX VISIBILITY ---------- */

div[data-testid="stAlert"] {
    background: #102D49 !important;
    border: 1px solid #38BDF8 !important;
    border-left: 5px solid #38BDF8 !important;
    border-radius: 12px !important;
    padding: 16px !important;
}

/* Make all information box text readable */
div[data-testid="stAlert"] *,
div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span {
    color: #F8FAFC !important;
    background-color: transparent !important;
    opacity: 1 !important;
}

/* Information box icon */
div[data-testid="stAlert"] svg {
    color: #38BDF8 !important;
    fill: #38BDF8 !important;
}



</style>

""", unsafe_allow_html=True)

# --------------------------------------------------
# 3. LOAD MODEL AND RESULTS
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    saved_data = joblib.load(MODEL_PATH)

    model = saved_data["model"]
    preprocessor = saved_data["preprocessor"]

    return model, preprocessor


@st.cache_data
def load_results():
    if RESULTS_PATH.exists():
        with open(RESULTS_PATH, "r") as file:
            return json.load(file)

    return {}


try:
    model, preprocessor = load_model()
    results = load_results()

except Exception as error:
    st.error(f"Could not load the trained model: {error}")
    st.stop()


# --------------------------------------------------
# 4. SIDEBAR
# --------------------------------------------------

st.sidebar.markdown("## 🛡️ NETGUARD")
st.sidebar.caption("Network Intrusion Detection System")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Upload & Detect",
        "Attack Alerts",
        "Model Insights",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Model Information")
st.sidebar.write("Algorithm: Random Forest")
st.sidebar.write("Dataset: NSL-KDD")
st.sidebar.write("Detection: Binary Classification")
st.sidebar.markdown("---")
st.sidebar.caption("Academic project prototype")


# --------------------------------------------------
# 5. HELPER FUNCTIONS
# --------------------------------------------------

def metric_card(label, value, note):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def read_uploaded_dataset(uploaded_file):
    """
    Read an NSL-KDD text or CSV file.
    Supports files containing 41 features, 42 columns
    (features + label), or 43 columns (including difficulty).
    """

    uploaded_file.seek(0)

    try:
        data = pd.read_csv(
            uploaded_file,
            header=None,
            skipinitialspace=True
        )

        # Remove completely empty columns
        data = data.dropna(axis=1, how="all")

        # Detect a header row if the file contains one
        first_value = str(data.iloc[0, 1]).strip().lower()

        if first_value == "protocol_type":
            data = data.iloc[1:].reset_index(drop=True)

        column_count = data.shape[1]

        if column_count == 43:
            data.columns = COLUMNS
            features = data[FEATURE_COLUMNS].copy()

        elif column_count == 42:
            data.columns = COLUMNS[:-1]
            features = data[FEATURE_COLUMNS].copy()

        elif column_count == 41:
            data.columns = FEATURE_COLUMNS
            features = data.copy()

        else:
            raise ValueError(
                f"Expected 41, 42, or 43 columns, but found {column_count}. "
                "Please upload an NSL-KDD dataset file."
            )

        return data, features

    except Exception as error:
        raise ValueError(f"Unable to read the dataset: {error}")


def get_attack_probability(model, transformed_data):
    """
    Find the probability for class 1 (attack).
    """

    if not hasattr(model, "predict_proba"):
        return np.full(len(transformed_data), np.nan)

    probabilities = model.predict_proba(transformed_data)
    classes = list(model.classes_)

    if 1 in classes:
        attack_index = classes.index(1)
    else:
        attack_index = int(np.argmax(classes))

    return probabilities[:, attack_index]


def get_severity(row):
    if row["Prediction"] == "Normal":
        return "Normal"

    confidence = row["Attack Confidence"]

    if pd.isna(confidence):
        return "Review"

    if confidence >= 90:
        return "High"

    if confidence >= 70:
        return "Medium"

    return "Low"


# --------------------------------------------------
# 6. MAIN HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🛡️ NETGUARD</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'AI-based Network Intrusion Detection and Security Analytics'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# 7. DASHBOARD PAGE
# --------------------------------------------------

if page == "Dashboard":

    st.header("Security Overview")

    st.markdown(
        "Monitor model performance and analyze network intrusion results."
    )

    accuracy = results.get("accuracy", 0)
    precision = results.get("precision", 0)
    recall = results.get("recall", 0)
    f1 = results.get("f1_score", 0)

    # Handle metrics saved as percentages or decimals
    def format_percentage(value):
        value = float(value)
        if value <= 1:
            value *= 100
        return f"{value:.2f}%"

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("MODEL ACCURACY", format_percentage(accuracy), "Test dataset")

    with c2:
        metric_card("PRECISION", format_percentage(precision), "Attack prediction precision")

    with c3:
        metric_card("RECALL", format_percentage(recall), "Attack detection recall")

    with c4:
        metric_card("F1 SCORE", format_percentage(f1), "Overall balance")

    st.markdown("---")

    st.subheader("Model Performance")

    chart_data = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
        "Score": [
            float(accuracy) * (100 if float(accuracy) <= 1 else 1),
            float(precision) * (100 if float(precision) <= 1 else 1),
            float(recall) * (100 if float(recall) <= 1 else 1),
            float(f1) * (100 if float(f1) <= 1 else 1)
        ]
    })

    fig, ax = plt.subplots(figsize=(9, 4))
    fig.patch.set_facecolor("#10243a")
    ax.set_facecolor("#10243a")

    bars = ax.bar(
        chart_data["Metric"],
        chart_data["Score"]
    )

    ax.set_ylim(0, 100)
    ax.set_ylabel("Score (%)", color="white")
    ax.tick_params(colors="white")
    ax.spines["bottom"].set_color("#607d99")
    ax.spines["left"].set_color("#607d99")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1,
            f"{height:.1f}%",
            ha="center",
            color="white"
        )

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")
    st.subheader("Confusion Matrix")

    confusion = results.get("confusion_matrix")

    if confusion is not None:
        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor("#10243a")
        ax.set_facecolor("#10243a")

        sns.heatmap(
            confusion,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Normal", "Attack"],
            yticklabels=["Normal", "Attack"],
            ax=ax
        )

        ax.set_xlabel("Predicted", color="white")
        ax.set_ylabel("Actual", color="white")
        ax.tick_params(colors="white")

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.info("Confusion matrix is not available in results.json.")

    st.info(
        "Upload a dataset from the Upload & Detect page to generate "
        "live detection statistics and attack alerts."
    )


# --------------------------------------------------
# 8. UPLOAD AND DETECT PAGE
# --------------------------------------------------

elif page == "Upload & Detect":

    st.header("Upload Network Dataset")

    st.write(
        "Upload an NSL-KDD TXT or CSV file to classify network records."
    )

    uploaded_file = st.file_uploader(
        "Choose your NSL-KDD dataset",
        type=["txt", "csv"]
    )

    if uploaded_file is not None:

        try:
            original_data, features = read_uploaded_dataset(uploaded_file)

            st.success("Dataset uploaded successfully!")

            st.write("Dataset preview")
            st.dataframe(original_data.head(10), use_container_width=True)

            st.write(
                f"Total records: **{len(features):,}** | "
                f"Input features: **{features.shape[1]}**"
            )

            if st.button("🚀 Run Intrusion Detection", use_container_width=True):

                with st.spinner("Analyzing network records..."):

                    transformed = preprocessor.transform(features)

                    predictions = model.predict(transformed)

                    probabilities = get_attack_probability(
                        model,
                        transformed
                    )

                    output = pd.DataFrame()

                    output["Prediction"] = np.where(
                        predictions == 1,
                        "Attack",
                        "Normal"
                    )

                    output["Attack Confidence"] = probabilities

                    output["Attack Confidence"] = (
                        output["Attack Confidence"] * 100
                    )

                    output["Severity"] = output.apply(
                        get_severity,
                        axis=1
                    )

                    # Add actual labels if present in uploaded data
                    if "label" in original_data.columns:
                        output["Actual Label"] = (
                            original_data["label"].astype(str).values
                        )

                    # Keep original record numbers
                    output.insert(
                        0,
                        "Record ID",
                        np.arange(1, len(output) + 1)
                    )

                    st.session_state["detection_results"] = output
                    st.session_state["detection_filename"] = uploaded_file.name

                st.success("Intrusion detection completed!")

        except Exception as error:
            st.error(f"Dataset processing failed: {error}")

    # Display results saved in session state
    if "detection_results" in st.session_state:

        output = st.session_state["detection_results"]

        total = len(output)
        attacks = int((output["Prediction"] == "Attack").sum())
        normal = total - attacks
        attack_rate = (attacks / total * 100) if total else 0

        st.markdown("---")
        st.subheader("Detection Summary")

        a, b, c, d = st.columns(4)

        with a:
            metric_card("TOTAL RECORDS", f"{total:,}", "Analyzed records")

        with b:
            metric_card("ATTACKS", f"{attacks:,}", "Predicted attacks")

        with c:
            metric_card("NORMAL", f"{normal:,}", "Predicted normal traffic")

        with d:
            metric_card("ATTACK RATE", f"{attack_rate:.2f}%", "Of uploaded records")

        st.markdown("---")
        st.subheader("Traffic Distribution")

        chart1, chart2 = st.columns(2)

        with chart1:
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.pie(
                [normal, attacks],
                labels=["Normal", "Attack"],
                autopct="%1.1f%%",
                startangle=90
            )
            ax.set_title("Normal vs Attack Traffic")
            st.pyplot(fig)
            plt.close(fig)

        with chart2:
            severity_counts = output["Severity"].value_counts()

            fig, ax = plt.subplots(figsize=(5, 4))
            severity_counts.plot(kind="bar", ax=ax)
            ax.set_title("Severity Distribution")
            ax.set_ylabel("Number of Records")
            ax.tick_params(axis="x", rotation=0)
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("---")
        st.subheader("Detection Results")

        filter_choice = st.selectbox(
            "Filter records",
            ["All", "Attack", "Normal", "High", "Medium", "Low"]
        )

        if filter_choice == "All":
            filtered = output

        elif filter_choice in ["Attack", "Normal"]:
            filtered = output[
                output["Prediction"] == filter_choice
            ]

        else:
            filtered = output[
                output["Severity"] == filter_choice
            ]

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        csv_data = output.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Detection Report (CSV)",
            data=csv_data,
            file_name="intrusion_detection_report.csv",
            mime="text/csv",
            use_container_width=True
        )


# --------------------------------------------------
# 9. ATTACK ALERTS PAGE
# --------------------------------------------------

elif page == "Attack Alerts":

    st.header("🚨 Intrusion Alerts")

    if "detection_results" not in st.session_state:

        st.warning(
            "No detection results available. Upload a dataset and run "
            "intrusion detection first."
        )

    else:

        output = st.session_state["detection_results"]

        attacks = output[
            output["Prediction"] == "Attack"
        ]

        st.metric("Total Attack Alerts", len(attacks))

        if attacks.empty:
            st.success("No attack predictions found in this dataset.")

        else:

            severity_filter = st.multiselect(
                "Select severity",
                ["High", "Medium", "Low"],
                default=["High", "Medium", "Low"]
            )

            filtered_alerts = attacks[
                attacks["Severity"].isin(severity_filter)
            ]

            st.dataframe(
                filtered_alerts,
                use_container_width=True,
                hide_index=True
            )

            high_count = int(
                (attacks["Severity"] == "High").sum()
            )

            medium_count = int(
                (attacks["Severity"] == "Medium").sum()
            )

            low_count = int(
                (attacks["Severity"] == "Low").sum()
            )

            x, y, z = st.columns(3)

            with x:
                metric_card("HIGH SEVERITY", high_count, "Review first")

            with y:
                metric_card("MEDIUM SEVERITY", medium_count, "Investigate")

            with z:
                metric_card("LOW SEVERITY", low_count, "Monitor")

            st.warning(
                "Severity is based on model confidence, not a validated "
                "real-world risk assessment. Investigate alerts before "
                "taking any security action."
            )


# --------------------------------------------------
# 10. MODEL INSIGHTS PAGE
# --------------------------------------------------

elif page == "Model Insights":

    st.header("🧠 Model Insights")

    st.write(
        "Understand which input features contribute most to the "
        "Random Forest model."
    )

    if hasattr(model, "feature_importances_"):

        try:
            feature_names = preprocessor.get_feature_names_out()
            importances = model.feature_importances_

            if len(feature_names) == len(importances):

                importance_df = pd.DataFrame({
                    "Feature": feature_names,
                    "Importance": importances
                })

                importance_df = importance_df.sort_values(
                    by="Importance",
                    ascending=False
                ).head(15)

                st.subheader("Top 15 Important Features")

                fig, ax = plt.subplots(figsize=(10, 6))

                ax.barh(
                    importance_df["Feature"][::-1],
                    importance_df["Importance"][::-1]
                )

                ax.set_xlabel("Feature Importance")
                ax.set_ylabel("Input Feature")
                ax.set_title("Random Forest Feature Importance")

                st.pyplot(fig)
                plt.close(fig)

                st.dataframe(
                    importance_df,
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.warning(
                    "Feature names do not match the trained model's "
                    "feature importance values."
                )

        except Exception as error:
            st.warning(f"Could not display feature importance: {error}")

    else:
        st.info("Feature importance is not supported by this model.")

    st.markdown("---")
    st.subheader("Prediction Confidence")

    if "detection_results" in st.session_state:

        output = st.session_state["detection_results"]

        st.write(
            "The confidence value represents the model's estimated "
            "probability for the attack class. It is not a guarantee "
            "that a prediction is correct."
        )

        confidence = output["Attack Confidence"].dropna()

        if not confidence.empty:

            fig, ax = plt.subplots(figsize=(9, 4))
            ax.hist(confidence, bins=20, edgecolor="black")
            ax.set_xlabel("Attack Confidence (%)")
            ax.set_ylabel("Number of Records")
            ax.set_title("Prediction Confidence Distribution")

            st.pyplot(fig)
            plt.close(fig)

        else:
            st.info("Confidence values are unavailable.")

    else:
        st.info(
            "Upload a dataset and run detection to see prediction "
            "confidence information."
        )


# --------------------------------------------------
# 11. ABOUT PROJECT PAGE
# --------------------------------------------------

elif page == "About Project":

    st.header("About the Project")

    st.markdown("""
    ### Network Intrusion Detection using Random Forest

    This project uses machine learning to classify network traffic
    records as normal or attack traffic.

    **Dataset:** NSL-KDD

    **Machine Learning Algorithm:** Random Forest Classifier

    **Preprocessing:**
    - Categorical feature encoding
    - Numerical feature handling
    - Binary label classification

    **Main Features:**
    - Network traffic classification
    - Intrusion alert generation
    - Model performance visualization
    - Feature importance analysis
    - Downloadable detection reports

    **Technology Stack:**
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Matplotlib and Seaborn
    - Streamlit
    - Joblib

    **Project limitation:**

    This is an academic prototype that analyzes uploaded NSL-KDD
    datasets. It does not currently capture or monitor live network
    traffic.
    """)

    st.info(
        "Future enhancement: integrate authorized live network traffic "
        "collection and real-time monitoring."
    )


# --------------------------------------------------
# 12. FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#829ab1; font-size:12px;">
        NETGUARD | Network Intrusion Detection System<br>
        Academic Machine Learning Project
    </div>
    """,
    unsafe_allow_html=True
)
