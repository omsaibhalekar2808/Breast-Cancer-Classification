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

- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest
- K-Nearest Neighbors (KNN)
- Decision Tree

The current Streamlit application uses Logistic Regression. The standalone script currently compares Logistic Regression and SVM.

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

- B (0): Benign
- M (1): Malignant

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

### Overview

Displays dataset information, classification categories, and model accuracy.

### Data Analysis

Provides dataset previews, diagnosis distribution, correlation analysis, and feature distribution.

### Model Training

Displays model performance metrics and confusion matrix visualizations.

### Prediction

Allows users to explore model predictions using dataset samples or manually entered feature values.

## 📁 Project Structure

```text
Breast-Cancer-Classification/
├── app.py
├── project.py
├── data.csv
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
└── screenshots/
```

## 🚀 Installation and Usage

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the Streamlit application

```bash
streamlit run app.py
```

### Run the standalone machine learning script

```bash
python project.py
```

Ensure that the dataset is available as `data.csv` in the project directory.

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

- Integrate additional models into the Streamlit application
- Hyperparameter tuning
- Cross-validation
- ROC curve and AUC visualization
- Improved preprocessing pipeline
- Cloud deployment

## 📚 Dataset Source

The dataset structure is consistent with the Wisconsin Diagnostic Breast Cancer dataset.

The exact source and redistribution permissions must be verified before publishing the dataset.

## ⚠️ Disclaimer

This project is developed for educational and research purposes only. It is not clinically validated and must not be used for medical diagnosis, treatment decisions, or as a substitute for professional medical advice.

## 📄 License

The original project code is intended to be released under the MIT License once the LICENSE file is added.

Third-party datasets are subject to their respective licensing terms.