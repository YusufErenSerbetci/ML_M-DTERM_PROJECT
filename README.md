# Machine Learning Midterm Project: Classification & Clustering Analysis

A comparative machine learning experimental study evaluating supervised classification algorithms (Decision Tree, K-Nearest Neighbors, Gaussian Naive Bayes) and unsupervised K-Means clustering across two benchmark datasets: **Breast Cancer Wisconsin** (Binary Classification) and **Wine Recognition** (Multi-class Classification).

---

## 📌 Project Overview

This project implements an end-to-end machine learning pipeline emphasizing strict evaluation protocols, data leakage prevention, hyperparameter exploration across multiple random seeds, manual confusion matrix validation, and cluster-to-label alignment analysis.

* **Breast Cancer Wisconsin Dataset:** 569 instances, 30 continuous features. Binary classification target: Class 0 (`malignant`) vs Class 1 (`benign`).
* **Wine Recognition Dataset:** 178 instances, 13 continuous features. Multi-class classification target: 3 classes (Class 0, Class 1, Class 2).
* **Experimental Integrity:** Stratified 70% train / 10% validation / 20% test splits replicated across 3 random seeds (`42`, `52`, `62`). A fixed 20% test set was isolated once under seed 42. Standardization parameters ($\mu, \sigma$) were derived strictly from training data (`X_train`) to avoid data leakage.

---

## 📂 Repository Structure

```text
ML_MIDTERM_PROJECT/
├── ML_Midterm_Report.pdf     # Academic Project Report (PDF)
├── breast_cancer.ipynb       # Notebook for Breast Cancer dataset analysis
├── wine.ipynb                # Notebook for Wine dataset analysis
├── requirements.txt          # Package dependencies
├── README.md                 # Project documentation
├── AI_DISCLOSURE.md          # AI use disclosure statement (Interactive Pair-Programming)
├── figures/                  # 12 exported visualization plots (.png)
└── results/                  # 6 official unified summary CSV files (.csv)