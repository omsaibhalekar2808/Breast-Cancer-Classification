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
- Manual feature input
- Dataset sample selection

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

The standalone Python script trains the following machine learning algorithms:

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
| Dataset file | data.csv |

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
8. Feature standardization using StandardScaler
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

- Dataset information
- Classification categories
- Original and cleaned dataset size
- Number of input features
- Model accuracy

### 📊 Data Analysis

- Dataset preview
- Missing value analysis
- Diagnosis distribution
- Bar chart and pie chart visualization
- Correlation analysis
- Feature distribution

### 🤖 Model Training

- Model performance evaluation
- Training and testing accuracy
- Performance metric visualization
- Confusion matrix visualization

### 🔮 Prediction

- Manual input of 30 tumor measurements
- Dataset sample selection
- Benign or malignant classification demonstration
- Model probability visualization

## 📁 Project Structure

```text
Breast-Cancer-Classification/
├── app.py
├── project.py
├── data.csv
├── requirements.txt
├── README.md
├── .gitignore
└── screenshots/
    ├── overview.png
    ├── data-analysis.png
    ├── model-training.png
    └── prediction.png
```

## 📄 File Description

| File | Description |
|---|---|
| app.py | Interactive Streamlit web application |
| project.py | Standalone machine learning training and analysis |
| data.csv | Breast cancer classification dataset |
| requirements.txt | Required Python libraries |
| README.md | Project documentation |
| .gitignore | Files excluded from Git version control |
| screenshots/ | Application screenshots |

## 🚀 Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Breast-Cancer-Classification.git
```

### 2. Navigate to the Project Directory

```bash
cd Breast-Cancer-Classification
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your web browser.

Default local URL:

```text
http://localhost:8501
```

### 5. Run the Standalone Machine Learning Script

```bash
python project.py
```

Ensure that `data.csv` is present in the same directory as `app.py` and `project.py`.

## 📸 Screenshots

### 🏠 Overview

![Overview](screenshots/overview.png)

### 📊 Data Analysis

![Data Analysis](screenshots/data-analysis.png)

### 🤖 Model Training

![Model Training](screenshots/model-training.png)

### 🔮 Prediction

![Prediction](screenshots/prediction.png)

## 📚 Dataset Source

The dataset structure is consistent with the Wisconsin Diagnostic Breast Cancer (WDBC) dataset.

Reference: [UCI Breast Cancer Wisconsin (Diagnostic) Dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)

The dataset contains numerical features describing cell nuclei characteristics, including:

- Radius
- Texture
- Perimeter
- Area
- Smoothness
- Compactness
- Concavity
- Concave points
- Symmetry
- Fractal dimension

The dataset file is provided as `data.csv`.

### Dataset Licensing

The exact original source and redistribution permissions of the CSV file must be verified before public distribution. Third-party dataset licensing terms apply independently of the project code.

## 🔮 Future Improvements

- Integrate additional machine learning models into the Streamlit application
- Hyperparameter tuning
- Cross-validation
- ROC curve and AUC visualization
- Improved preprocessing pipeline
- Prevention of data leakage
- Model saving and loading
- Improved user interface
- Cloud deployment

## ⚠️ Disclaimer

This project is developed for educational and research purposes only.

The machine learning models are not clinically validated and must not be used for medical diagnosis, treatment decisions, or as a substitute for professional medical advice.

Model predictions and probabilities are intended solely for machine learning demonstrations.

## 📄 License

A software license has not yet been added to this repository.

Third-party datasets are subject to their respective licensing terms.

## ⭐ Support

If you find this project useful, consider giving the repository a star on GitHub.

---

Made with Python, Machine Learning, and Streamlit.