import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score,precision_score, recall_score,confusion_matrix,f1_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
data = pd.read_csv(BASE_DIR / "data.csv")
data.info()

missing_value = data.isnull().sum()
filter_missing_value = missing_value[missing_value > 0]
print(filter_missing_value)

df = data.drop(columns=['id', 'Unnamed: 32'])
df.info()

df_numeric = df.drop(columns='diagnosis')

Q1  = df_numeric.quantile(0.25)
Q3  = df_numeric.quantile(0.75)
IQR = Q3 - Q1

condition = ~((df_numeric < (Q1 - 1.5 * IQR)) |
              (df_numeric > (Q3 + 1.5 * IQR))).any(axis=1)

df_clean = df[condition]

y = df_clean['diagnosis'].map({'B':0,'M':1})
X = df_clean.drop(columns='diagnosis')
y.info()

data_clean = pd.concat([X,y], axis=1)

target_corr = data_clean.corr()['diagnosis']
target_corr_sorted = target_corr.sort_values(ascending=False)
plt.figure(figsize=(10, 6))
ax = target_corr_sorted.plot(kind='bar')
plt.title(f'Correlation with diagnosis')
plt.xlabel('Variables')
plt.ylabel('Correlation Coefficient')
for i, value in enumerate(target_corr_sorted):
    ax.text(i, value + 0.01, f'{value:.2f}', 
            ha='center', va='bottom', fontsize=8)

plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

X = data_clean.drop(columns='diagnosis')
y = data_clean['diagnosis']

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

lr = LogisticRegression(max_iter=10000).fit(x_train,y_train)
svm =SVC(probability=True).fit(x_train,y_train)
rf =RandomForestClassifier().fit(x_train,y_train)
knn = KNeighborsClassifier().fit(x_train, y_train)
dt = DecisionTreeClassifier().fit(x_train, y_train)

def evaluate_model(model, x_train, y_train, x_test, y_test):

    y_train_pred = model.predict(x_train)
    y_test_pred = model.predict(x_test)
    cm = confusion_matrix(y_test, y_test_pred)


    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(x_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_prob)
    else:
        roc_auc = None

    result = {
        'Accuracy (Train)': accuracy_score(y_train, y_train_pred),
        'Accuracy (Test)': accuracy_score(y_test, y_test_pred),
        'Precision': precision_score(y_test, y_test_pred),
        'Recall': recall_score(y_test, y_test_pred),
        'F1-Score': f1_score(y_test, y_test_pred),
        'Confusion Matrix': cm
    }

    return result


results = {    
    'Support Vector Machine (SVM)': evaluate_model(svm, x_train, y_train, x_test, y_test),
    'Logistic Regression (LR)': evaluate_model(lr, x_train, y_train, x_test, y_test)
}

rows = []

for model_name, metrics in results.items():
    rows.append({
        'Model': model_name,
        'Accuracy (Test)': metrics['Accuracy (Test)'],
        'Accuracy (Train)': metrics['Accuracy (Train)'],
        'Precision': metrics['Precision'],
        'Recall': metrics['Recall'],
        'F1-Score': metrics['F1-Score'],
    })

for model_name, metrics in results.items():
    plt.figure(figsize=(4,4))
    sns.heatmap(metrics['Confusion Matrix'], 
                annot=True, 
                fmt='d', 
                cmap='Blues')
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

summary = pd.DataFrame(rows)
print(summary)