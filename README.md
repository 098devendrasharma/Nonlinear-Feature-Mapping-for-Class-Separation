# Nonlinear Feature Mapping for Class Separation

## 📌 Overview

This project demonstrates how nonlinear feature mapping can transform data that is not linearly separable into a higher-dimensional feature space where linear classification becomes possible.

In many real-world machine learning problems, classes cannot be separated using a straight line (or hyperplane). By applying nonlinear transformations such as polynomial feature expansion, we can improve class separability and enable linear classifiers to perform effectively.

---

## 🎯 Problem Statement

In binary classification tasks, some datasets are **non-linearly separable** in their original feature space.

For example:
- Data points forming circular or curved patterns
- Overlapping class distributions
- Nonlinear decision boundaries

Traditional linear classifiers (e.g., Logistic Regression, Linear SVM) fail in such scenarios.

The problem is:
> How can we transform the original feature space so that the data becomes linearly separable?

---

## 💡 Solution Approach

This project applies **Nonlinear Feature Mapping** to solve the problem:

1. Start with original features (e.g., x₁, x₂).
2. Apply nonlinear transformations such as:
   - Polynomial features (x₁², x₂², x₁x₂)
   - Higher-order combinations
3. Train a linear classifier on the transformed feature space.
4. Visualize the improvement in class separation.

This technique is conceptually related to the **Kernel Trick** used in Support Vector Machines (SVM).

---

## 📂 Project Structure

```
Nonlinear Feature Mapping for Class Separation/
│
├── data/
│ └── train.csv # Generated dataset
│
├── models/
│ └── svm_rbf.pkl # Trained SVM model
│
├── src/
│ └── kernel_separability/
│ ├── init.py
│ ├── generate_data.py # Generate synthetic dataset
│ ├── preprocess.py # Data preprocessing & scaling
│ ├── train_svm_rbf.py # Train SVM with RBF & GridSearchCV
│ └── evaluate.py # Evaluate trained model
│
├── main.py # Optional: run entire pipeline
├── README.md # This file
├── requirements.txt # Python dependencies
├── pyproject.toml # Project config
└── .gitignore # Files to ignore in Git
```