import numpy as np
import pandas as pd
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from pathlib import Path

st.set_page_config(
    page_title="Breast Cancer Classification",
    page_icon="🧬",
    layout="wide"
)

st.title("🧬 Breast Cancer Classification")
st.write("Machine Learning project using classification")

@st.cache_data
def load_data():
    BASE_DIR = Path(__file__).resolve().parent
    data = pd.read_csv(BASE_DIR / "data.csv")
    return data

try:
    data = load_data()

except FileNotFoundError:
    st.error("❌ data.csv not found. Put data.csv in the same folder as app.py.")
    st.stop()

st.sidebar.title("📌 Project Menu")
page = st.sidebar.radio(
    "Select Section",
    [
        "🏠 Overview",
        "📊 Data Analysis",
        "🤖 Model Training",
        "🔮 Prediction"
    ]
)

df = data.copy()

columns_to_remove = []

if "id" in df.columns:
    columns_to_remove.append("id")

if "Unnamed: 32" in df.columns:
    columns_to_remove.append("Unnamed: 32")


df = df.drop(
    columns=columns_to_remove,
    errors="ignore"
)

df = df.dropna()

df_numeric = df.drop(columns="diagnosis")

Q1 = df_numeric.quantile(0.25)
Q3 = df_numeric.quantile(0.75)

IQR = Q3 - Q1


condition = ~(
    (
        df_numeric <
        (Q1 - 1.5 * IQR)
    )
    |
    (
        df_numeric >
        (Q3 + 1.5 * IQR)
    )
).any(axis=1)


df_clean = df[condition].copy()
y = df_clean["diagnosis"].map({"B": 0,"M": 1})

X = df_clean.drop(columns="diagnosis")

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.20,random_state=42,stratify=y)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

lr = LogisticRegression(max_iter=10000)



lr.fit(X_train_scaled,y_train)


def evaluate_model(
    model,
    X_train,
    y_train,
    X_test,
    y_test
):

    train_prediction = model.predict(X_train)
    test_prediction = model.predict(X_test)
    cm = confusion_matrix(y_test,test_prediction)
    r2 = r2_score(y_test,test_prediction)

    if hasattr(
        model,
        "predict_proba"
    ):

        probability = model.predict_proba(
            X_test
        )[:, 1]

    else:
        print()

    return {
        "Accuracy (Train)":
            accuracy_score(
                y_train,
                train_prediction
            ),

        "Accuracy (Test)":
            accuracy_score(
                y_test,
                test_prediction
            ),

        "Precision":
            precision_score(
                y_test,
                test_prediction,
                zero_division=0
            ),

        "Recall":
            recall_score(
                y_test,
                test_prediction,
                zero_division=0
            ),

        "F1-Score":
            f1_score(
                y_test,
                test_prediction,
                zero_division=0
            ),

        "Confusion Matrix":
            cm,

        "R2 Score":
            r2
    }

lr_results = evaluate_model(
    lr,
    X_train_scaled,
    y_train,
    X_test_scaled,
    y_test
)

summary = pd.DataFrame({

    "Model": [
        "Logistic Regression"
    ],

    "Accuracy (Train)": [
        lr_results["Accuracy (Train)"]
    ],

    "Accuracy (Test)": [
        lr_results["Accuracy (Test)"]
    ],

    "Precision": [
        lr_results["Precision"]
    ],

    "Recall": [
        lr_results["Recall"]
    ],

    "F1-Score": [
        lr_results["F1-Score"]
    ],
    "R2 Score": [
        lr_results["R2 Score"]
    ]

})

best_index = summary[
    "Accuracy (Test)"
].idxmax()


best_model_name = summary.loc[
    best_index,
    "Model"
]


best_accuracy = summary.loc[
    best_index,
    "Accuracy (Test)"
]


if best_model_name == "Logistic Regression":

    best_model = lr

# else:

#     best_model = svm

if page == "🏠 Overview":

    st.header("📌 Project Overview")

    st.write("The dataset contains two classes:")

    col1, col2 = st.columns(2)


    with col1:

        st.success(
            "🟢 B = Benign"
        )

        st.write(
            "Benign means the tumor is classified as non-malignant."
        )


    with col2:

        st.error(
            "🔴 M = Malignant"
        )

        st.write(
            "Malignant means the tumor is classified as malignant."
        )


    st.subheader(
        "📊 Dataset Information"
    )


    c1, c2, c3, c4 = st.columns(4)


    c1.metric(
        "Original Rows",
        len(data)
    )


    c2.metric(
        "Clean Rows",
        len(df_clean)
    )


    c3.metric(
        "Features",
        X.shape[1]
    )


    c4.metric(
        "Best Accuracy",
        f"{best_accuracy * 100:.2f}%"
    )


    st.subheader("🤖 Machine Learning Models")
    st.write("Classification algorithms going to used:")
    st.write("1. Logistic Regression")

    st.info(
        f"🏆 Best Model: {best_model_name} "
        f"with {best_accuracy * 100:.2f}% test accuracy."
    )

elif page == "📊 Data Analysis":

    st.header(
        "📊 Data Analysis"
    )

    st.subheader(
        "Dataset Preview"
    )


    st.dataframe(
        data.head(20),
        use_container_width=True
    )

    st.subheader(
        "Missing Values"
    )


    missing = data.isnull().sum()

    missing = missing[
        missing > 0
    ]


    if len(missing) == 0:

        st.success(
            "✅ No missing values found."
        )

    else:

        st.dataframe(
            missing
        )

    st.subheader(
        "🎯 Diagnosis Distribution"
    )


    counts = df_clean[
        "diagnosis"
    ].value_counts()


    col1, col2 = st.columns(2)


    with col1:

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )


        ax.bar(
            ["Benign (B)", "Malignant (M)"],
            [
                counts.get("B", 0),
                counts.get("M", 0)
            ]
        )


        ax.set_xlabel(
            "Diagnosis"
        )

        ax.set_ylabel(
            "Number of Samples"
        )

        ax.set_title(
            "Benign vs Malignant"
        )


        st.pyplot(fig)


    with col2:

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )


        ax.pie(

            [
                counts.get("B", 0),
                counts.get("M", 0)
            ],

            labels=[
                "Benign",
                "Malignant"
            ],

            autopct="%1.1f%%",

            startangle=90

        )


        ax.set_title(
            "Diagnosis Percentage"
        )


        st.pyplot(fig)

    st.subheader(
        "📈 Correlation with Diagnosis"
    )


    correlation_data = pd.concat(
        [X, y.rename("diagnosis")],
        axis=1
    )


    target_corr = correlation_data.corr()[
        "diagnosis"
    ]


    target_corr_sorted = target_corr.sort_values(
        ascending=False
    )


    fig, ax = plt.subplots(
        figsize=(12, 6)
    )


    target_corr_sorted.plot(
        kind="bar",
        ax=ax
    )


    ax.set_title(
        "Correlation with Diagnosis"
    )


    ax.set_xlabel(
        "Variables"
    )


    ax.set_ylabel(
        "Correlation Coefficient"
    )


    plt.xticks(
        rotation=90
    )


    plt.tight_layout()


    st.pyplot(fig)

    st.subheader(
        "📉 Feature Distribution"
    )


    selected_feature = st.selectbox(

        "Select Feature",

        X.columns

    )


    fig, ax = plt.subplots(
        figsize=(10, 5)
    )


    ax.hist(

        df_clean[
            df_clean["diagnosis"] == "B"
        ][selected_feature],

        alpha=0.6,

        label="Benign"

    )


    ax.hist(

        df_clean[
            df_clean["diagnosis"] == "M"
        ][selected_feature],

        alpha=0.6,

        label="Malignant"

    )


    ax.set_title(
        f"Distribution of {selected_feature}"
    )


    ax.set_xlabel(
        selected_feature
    )


    ax.set_ylabel(
        "Frequency"
    )


    ax.legend()


    st.pyplot(fig)

elif page == "🤖 Model Training":

    st.header(
        "🤖 Model Training & Comparison"
    )

    st.subheader(
        "📊 Model Performance"
    )

    display_summary = summary.copy()

    metric_columns = [
        "Accuracy (Train)",
        "Accuracy (Test)",
        "Precision",
        "Recall",
        "F1-Score",
        "R2 Score"
    ]

    for column in metric_columns:

        display_summary[column] = (

            display_summary[column] * 100

        ).round(2).astype(str) + "%"


    st.dataframe(
        display_summary,
        use_container_width=True
    )

    st.subheader(
        "🏆 Accuracy Comparison"
    )


    fig, ax = plt.subplots(
        figsize=(8, 5)
    )


    ax.bar(

        summary["Model"],

        summary["Accuracy (Test)"]

    )


    ax.set_ylim(
        0,
        1
    )


    ax.set_ylabel(
        "Accuracy"
    )


    ax.set_title(
        "Test Accuracy Comparison"
    )


    for i, value in enumerate(
        summary["Accuracy (Test)"]
    ):

        ax.text(

            i,

            value + 0.02,

            f"{value * 100:.2f}%",

            ha="center"

        )


    plt.xticks(
        rotation=15
    )


    plt.tight_layout()


    st.pyplot(fig)

    st.subheader(
        "📈 All Performance Metrics"
    )


    metric_data = summary.set_index(
        "Model"
    )[

        [
            "Accuracy (Test)",
            "Precision",
            "Recall",
            "F1-Score",
            "R2 Score"
        ]

    ]


    st.bar_chart(
        metric_data
    )

    st.subheader(
        "🔲 Confusion Matrices"
    )


    col1= st.columns(2)[0]


    with col1:

        fig, ax = plt.subplots(
            figsize=(6, 5)
        )


        sns.heatmap(

            lr_results["Confusion Matrix"],

            annot=True,

            fmt="d",

            cmap="Blues",

            xticklabels=[
                "Benign",
                "Malignant"
            ],

            yticklabels=[
                "Benign",
                "Malignant"
            ],

            ax=ax

        )


        ax.set_title(
            "Logistic Regression"
        )


        ax.set_xlabel(
            "Predicted"
        )


        ax.set_ylabel(
            "Actual"
        )


        st.pyplot(fig)

    st.success(

        f"""
        🏆 Best Model: {best_model_name}

        Test Accuracy:
        {best_accuracy * 100:.2f}%
        """

    )

elif page == "🔮 Prediction":

    st.header(
        "🔮 Real-Time Prediction"
    )


    st.write(
        "Enter the 30 tumor measurements below."
    )


    st.info(
        "You can use a dataset row for demonstration."
    )

    sample_option = st.selectbox(

        "Select Dataset Sample",

        [
            "Manual Input"
        ]
        +
        [
            f"Sample {i + 1}"
            for i in range(
                min(10, len(df_clean))
            )
        ]

    )


    if sample_option == "Manual Input":

        default_values = X.median()

    else:

        sample_number = int(
            sample_option.split(" ")[1]
        ) - 1

        default_values = X.iloc[
            sample_number
        ]

    input_values = {}


    for start in range(
        0,
        len(X.columns),
        3
    ):

        cols = st.columns(3)


        for j, col in enumerate(cols):

            index = start + j


            if index < len(X.columns):

                feature = X.columns[
                    index
                ]


                input_values[
                    feature
                ] = col.number_input(

                    feature,

                    value=float(
                        default_values[
                            feature
                        ]
                    ),

                    format="%.6f"

                )


    input_df = pd.DataFrame(
        [input_values],
        columns=X.columns
    )

    if st.button(
        "🔍 Predict",
        type="primary",
        use_container_width=True
    ):

        prediction = best_model.predict(
            scaler.transform(
                input_df
            )
        )[0]


        probability = best_model.predict_proba(
            scaler.transform(
                input_df
            )
        )[0]

        if prediction == 0:

            st.success(
                "🟢 Prediction: BENIGN (B)"
            )

        else:

            st.error(
                "🔴 Prediction: MALIGNANT (M)"
            )

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Benign Probability",
                f"{probability[0] * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Malignant Probability",
                f"{probability[1] * 100:.2f}%"
            )

        st.subheader(
            "📊 Prediction Probability"
        )


        probability_df = pd.DataFrame({

            "Class": [
                "Benign",
                "Malignant"
            ],

            "Probability": [
                probability[0],
                probability[1]
            ]

        })


        fig, ax = plt.subplots(
            figsize=(7, 4)
        )


        ax.bar(

            probability_df["Class"],

            probability_df["Probability"]

        )


        ax.set_ylim(
            0,
            1
        )


        ax.set_ylabel(
            "Probability"
        )


        ax.set_title(
            "Prediction Probability"
        )


        for i, value in enumerate(
            probability_df["Probability"]
        ):

            ax.text(

                i,

                value + 0.02,

                f"{value * 100:.2f}%",

                ha="center"

            )


        st.pyplot(fig)

st.divider()