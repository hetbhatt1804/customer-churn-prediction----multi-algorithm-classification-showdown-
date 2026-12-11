# Customer Churn Prediction — Multi-Algorithm Classification Showdown

## Project Overview

This project predicts telecom customer churn using Supervised Learning classification models (`KNN`, `Gaussian Naive Bayes`, `SVM`, and `Decision Tree`). It covers exploratory data analysis (EDA), feature engineering, class imbalance handling (SMOTE vs `class_weight='balanced'`), hyperparameter tuning, model comparison, error analysis, and exporting a reusable scikit-learn pipeline (`churn_model.pkl`).

## Dataset

* **Name:** IBM Telco Customer Churn Dataset (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)
* **Kaggle Link:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn
* **Size:** 7,043 rows, 21 columns
* **Target:** `Churn` (`Yes` = churned, `No` = retained)

## Repository Structure

* `CustomerChurn_SupervisedLearning.ipynb` — Complete notebook with theory notes, EDA, preprocessing, model training, evaluation, and error analysis.
* `churn_model.pkl` — Saved preprocessing + classifier pipeline (`StandardScaler` + best model).
* `summary_report.md` — Summary of findings, metric comparison, churn signals, and recommendations.
* `requirements.txt` — Python dependencies required to run the notebook.
* `README.md` — Project overview and setup instructions.

## How to Run

1. Clone the repository:

   ```bash
   git clone https://github.com/<your-username>/telco-churn-supervised-learning.git
   cd telco-churn-supervised-learning
   ```
2. Install required libraries:

   ```bash
   pip install -r requirements.txt
   ```
3. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from the Kaggle link above and place it in the project root folder.
4. Open and run `CustomerChurn_SupervisedLearning.ipynb` in Jupyter Notebook or VS Code.

## Key Results & Workflow

* **Preprocessing & Features:** Cleaned `TotalCharges`, engineered `tenure_group`, `num_services`, and `AutoPay`, encoded categorical features, applied a stratified 80/20 train-test split, scaled numerical features with `StandardScaler`, and balanced training data using `SMOTE`.
* **Models Compared:** K-Nearest Neighbours (KNN), Gaussian Naive Bayes, Support Vector Machine (RBF SVM), and Decision Tree Classifier.
* **Evaluation Focus:** Evaluated on Accuracy, Precision, Recall (Churn class), F1-Score, ROC-AUC, and training time, prioritizing Recall to minimize costly False Negatives.