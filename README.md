# 🛒 Customer Purchase Prediction (Machine Learning Project)

## 📌 Project Overview
This project predicts whether a customer will purchase a product based on demographics and online activity.  
It demonstrates the use of **Logistic Regression** for binary classification in Machine Learning.

---

## 🎯 Objective
- Predict customer purchase behavior (Yes/No).  
- Help e-commerce platforms target offers effectively.  

---

## 🗂 Dataset
The dataset includes features such as:
- Age  
- Gender  
- Annual Income  
- Browsing Time (minutes)  
- Pages Visited  
- Ad Clicked (Yes/No)  
- Purchased (Target Variable: 1 = Yes, 0 = No)  

---
# Customer Purchase Prediction using Machine Learning

# Step 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Step 2: Create a sample dataset
data = {
    "Age": [22,25,47,52,46,56,55,60,38,27,49,31,40,45,23,36,59,61,58,39],
    "Gender": ["Male","Female","Female","Male","Female","Male","Female","Male",
               "Female","Male","Male","Female","Female","Male","Male","Female","Male","Female","Male","Female"],
    "Annual_Income": [20000,25000,52000,58000,49000,60000,65000,70000,48000,30000,
                      52000,33000,45000,47000,24000,40000,75000,80000,72000,46000],
    "Browsing_Time": [15,20,35,40,32,50,48,60,38,22,42,28,31,37,18,29,55,62,57,36],
    "Pages_Visited": [5,7,15,18,14,20,19,22,13,6,17,8,12,15,7,10,21,23,20,14],
    "Ad_Clicked": ["No","Yes","Yes","No","Yes","Yes","No","Yes","No","Yes",
                   "Yes","No","Yes","No","Yes","No","Yes","No","Yes","No"],
    "Purchased": [0,1,1,0,1,1,0,1,0,1,
                  1,0,1,0,1,0,1,0,1,0]
} code

df = pd.DataFrame(data)
print("Dataset:\n", df.head())

# Step 3: Data Preprocessing
df = pd.get_dummies(df, drop_first=True)  # Convert categorical variables into numeric

X = df.drop("Purchased", axis=1)
y = df["Purchased"]

# Train-Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 4: Train Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Step 5: Predictions
y_pred = model.predict(X_test)

# Step 6: Evaluation
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Step 7: Visualization
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, cmap="Blues", fmt="d")
plt.title("Confusion Matrix Heatmap")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


## ⚙️ Tech Stack
- Python 🐍  
- Pandas, NumPy  
- Scikit-learn  
- Matplotlib, Seaborn  

---

## 🚀 Steps in the Project
1. Data Preprocessing  
2. Train-Test Split (80-20)  
3. Model Training (Logistic Regression)  
4. Evaluation (Accuracy, Precision, Recall, F1-Score, Confusion Matrix)  
5. Visualization (Heatmap of Confusion Matrix)  

---

## 📊 Results
- Achieved good accuracy with Logistic Regression.  
- Balanced performance across Precision, Recall, and F1-score.  
- Visualized confusion matrix for classification results.  

---

## 🔮 Future Scope
- Implement advanced models (Random Forest, XGBoost, Neural Networks).  
- Use real-world datasets from Kaggle/UCI.  
- Deploy using **Flask** or **Streamlit** for real-time predictions.  

---

## 📂 Files in this Repository
- `customer_purchase_prediction.py` → Python code  
- `customer_data.csv` → Dataset  
- `Customer_Purchase_Prediction_Project_Report.pdf` → Project Report  
- `Customer_Purchase_Prediction_Project_Presentation.pptx` → Project Presentation  

---

## 🙌 Acknowledgements
This project was created as part of my Machine Learning learning journey.  
Feedback and suggestions are always welcome!

