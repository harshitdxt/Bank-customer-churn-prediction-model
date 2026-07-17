# Bank Customer Churn Prediction

## About

This project is part of my machine learning learning journey, where I built a complete workflow for predicting customer churn using a banking dataset.

The goal is to identify customers who are likely to leave the bank so that the business can take proactive steps to retain them.

The project covers the complete process from loading the data to training, evaluating, saving, and reusing a machine learning model.

---

## Dataset

The project uses a Bank Customer Churn dataset containing 10,000 customer records.

Features include:

- Credit Score
- Country
- Gender
- Age
- Tenure
- Balance
- Number of Products
- Credit Card Status
- Active Member Status
- Estimated Salary

Target Variable:

- `0` → Customer stays
- `1` → Customer churns

---

## Tech Stack

- Python
- Pandas
- Scikit-learn
- Joblib

---

## Workflow

- Load the dataset
- Explore and validate the data
- Preprocess the data
- Encode categorical features
- Split the dataset into training and testing sets
- Train a Logistic Regression model
- Evaluate model performance
- Save the trained model
- Load the saved model for predictions

---

## Model Evaluation

I trained and compared two versions of Logistic Regression.

### Default Logistic Regression

- Accuracy: **81.5%**
- Churn Recall: **21%**

The default model achieved higher accuracy but identified only a small percentage of customers who were actually going to churn.

### Logistic Regression with `class_weight="balanced"`

- Accuracy: **70.45%**
- Churn Recall: **72%**

Although the overall accuracy decreased, the model became much better at identifying customers who were likely to churn.

Since the objective of a churn prediction system is to detect customers at risk of leaving, the balanced model was chosen as the final model.

---

## Project Structure

```
bank-customer-churn-prediction/
│
├── data/
│   └── Bank_Churn.csv
│
├── output/
│   └── churn_model.pkl
│
├── src/
│   └── ml_workflow.py
│
├── requirements.txt
└── README.md
```

---

## What I Learned

Through this project I learned how to:

- Build an end-to-end machine learning workflow
- Preprocess real-world data
- Train a Logistic Regression model
- Evaluate a classification model using Accuracy, Precision, Recall and F1-score
- Understand the impact of class imbalance
- Improve recall using `class_weight="balanced"`
- Save and reload trained models using Joblib

---

## Future Improvements

Some improvements I would like to explore in the future:

- Feature scaling
- Random Forest
- XGBoost
- SMOTE for handling class imbalance
- Model deployment using Flask or FastAPI

---
