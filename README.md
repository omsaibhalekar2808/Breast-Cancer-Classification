# 🧬 Breast Cancer Classification

A machine learning-based breast cancer classification application developed using Python, Scikit-learn, and Streamlit.

The project explores tumor measurements and classifies samples into two categories: Benign (B) and Malignant (M).

## ✨ Features

- Machine learning-based binary classification
- Interactive Streamlit dashboard
- Exploratory Data Analysis (EDA)
- Missing value detection
- IQR-based outlier removal
- Feature standardization
- Correlation analysis
- Model performance evaluation
- Confusion matrix visualization
- Interactive classification demonstration
- Prediction probability visualization
- Manual feature input and dataset sample selection

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Numerical computation |
| Pandas | Data processing |
| Scikit-learn | Machine learning |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Streamlit | Interactive web application |

## 🤖 Machine Learning Algorithms

The standalone Python script trains the following algorithms:

- Logistic Regression (LR)
- Support Vector Machine (SVM)
- Random Forest (RF)
- K-Nearest Neighbors (KNN)
- Decision Tree (DT)

The current Streamlit application uses Logistic Regression, while the standalone Python script evaluates and compares Logistic Regression and Support Vector Machine.

## 📊 Dataset Information

| Attribute | Details |
|---|---|
| Original samples | 569 |
| Samples after outlier removal | 398 |
| Input features | 30 |
| Benign samples (original) | 357 |
| Malignant samples (original) | 212 |
| Target variable | Diagnosis |
| Training split | 80% |
| Testing split | 20% |

### Target Classes

- 🟢 B (0): Benign
- 🔴 M (1): Malignant

## ⚙️ Machine Learning Workflow

1. Dataset loading
2. Data preprocessing
3. Missing value handling
4. Outlier removal using IQR
5. Target label encoding
6. Exploratory data analysis
7. Training and testing split
8. Feature standardization
9. Model training
10. Model evaluation
11. Classification demonstration

## 📈 Evaluation Metrics

- Training Accuracy
- Testing Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## 🖥️ Application Modules

### 🏠 Overview

Displays dataset information, classification categories, and model accuracy.

### 📊 Data Analysis

Provides dataset previews, missing value analysis, diagnosis distribution, correlation analysis, and feature distribution.

### 🤖 Model Training

Displays model performance metrics, accuracy visualizations, and confusion matrices.

### 🔮 Prediction

Allows users to explore model predictions using dataset samples or manually entered feature values for educational demonstrations.

## 📁 Project Structure

```text
Breast-Cancer-Classification/
├── app.py
├── project.py
├── requirements.txt
├── README.md
├── .gitignore
└── screenshots/
    ├── overview.png
    ├── data-analysis.png
    ├── model-training.png
    └── prediction.png
```

Note: The `data.csv` file is required to run the application but is not included in this repository.

## 🚀 Installation and Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare the Dataset

- Obtain the dataset from its original source.
- Rename the dataset to `data.csv`.
- Place it in the same directory as `app.py` and `project.py`.

### 3. Run the Streamlit Application

```bash
streamlit run app.py
```

### 4. Run the Standalone Machine Learning Script

```bash
python project.py
```

## 📸 Screenshots

### Overview

![Overview](screenshots/overview.png)

### Data Analysis

![Data Analysis](screenshots/data-analysis.png)

### Model Training

![Model Training](screenshots/model-training.png)

### Prediction

![Prediction](screenshots/prediction.png)

## 🔮 Future Improvements

- Integrate additional machine learning models into the Streamlit application
- Hyperparameter tuning
- Cross-validation
- ROC curve and AUC visualization
- Improved preprocessing pipeline
- Prevent data leakage during preprocessing
- Improved user interface
- Cloud deployment

## 📚 Dataset Source

The dataset structure is consistent with the Wisconsin Diagnostic Breast Cancer (WDBC) dataset.

Reference: [UCI Breast Cancer Wisconsin (Diagnostic) Dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)

The exact source of the dataset used in this project and its redistribution permissions have not yet been verified.

Therefore, the `data.csv` file is not included in this repository.

Users must obtain the dataset separately and place it in the project directory before running the application.

## ⚠️ Disclaimer

This project is developed for educational and research purposes only.

The machine learning model is not clinically validated and must not be used for medical diagnosis, treatment decisions, or as a substitute for professional medical advice.

Model predictions and probabilities are intended solely for machine learning demonstrations.

## 📄 License

A software license has not yet been added to this repository.

The original project code is intended to be released under the MIT License in the future.

Third-party datasets are subject to their respective licensing terms.

## ⭐ Support

If you find this project useful, consider giving the repository a star on GitHub.
