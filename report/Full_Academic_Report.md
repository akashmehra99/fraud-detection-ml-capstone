# Comparative Analysis of Machine Learning Classifiers and Anomaly Detection Techniques for Credit Card Fraud Detection

**MSc Data Science Capstone Project**

---

## 1. Introduction

### Financial Fraud Overview

Financial fraud has evolved into a global epidemic, costing the global economy trillions of dollars annually. As digital transactions become the primary mode of commerce, the surface area for fraudulent activities has expanded exponentially. Credit card fraud, specifically, involves the unauthorized use of a cardholder's account information to perform transactions or withdraw funds. Unlike traditional theft, digital fraud is often characterized by its speed, scale, and the anonymity of the perpetrators, making manual detection nearly impossible.

### Machine Learning in Fraud Detection

Traditional fraud detection systems relied heavily on rule-based engines. These systems used static thresholds (e.g., "flag if transaction > $5000") to identify suspicious activity. However, fraudsters are increasingly sophisticated, constantly adapting their tactics to bypass these rigid rules. Machine Learning (ML) offers a paradigm shift. By training algorithms on historical transaction data, ML models can learn complex, non-linear patterns that distinguish legitimate behavior from fraudulent anomalies. These models can process thousands of features simultaneously and provide real-time risk scores for every transaction.

### Project Motivation

The motivation behind this project is to address the "cat-and-mouse" game between financial institutions and fraudsters. Specifically, this study focuses on the extreme class imbalance problem—where fraudulent transactions are a tiny fraction of the total—and evaluates whether modern ensemble methods like Random Forest and XGBoost, combined with over-sampling techniques like SMOTE, can outperform traditional anomaly detection methods like Isolation Forest. The goal is to provide a robust framework for financial institutions to minimize losses while maintaining a seamless customer experience.

---

## 2. Problem Statement

### Need to Detect Fraudulent Transactions

The primary problem addressed in this study is the identification of fraudulent transactions within a massive stream of legitimate data. Even a small percentage of undetected fraud can lead to significant financial liabilities, regulatory penalties, and a loss of brand reputation. Conversely, over-aggressive detection leads to "false positives," where legitimate transactions are blocked, causing customer frustration and churn.

### Research Questions

This study seeks to answer the following key questions:

1.  **Can supervised Machine Learning effectively identify fraud in highly imbalanced datasets?**
2.  **Which classifier performs best when optimized for Recall (minimizing False Negatives)?**
3.  **How does unsupervised Anomaly Detection (Isolation Forest) compare to balanced supervised learning?**
4.  **What are the key features that distinguish fraudulent transactions from legitimate ones?**

---

## 3. Methodology

### Dataset Selection

The study utilizes the "Credit Card Fraud Detection" dataset from the ULB Machine Learning Group. It contains 284,807 transactions made by European cardholders in September 2013. The dataset is characterized by:

- **Features:** 30 numerical input variables (V1-V28 are PCA-transformed, 'Time', and 'Amount').
- **Target:** 'Class' (1 for fraud, 0 for legitimate).
- **Imbalance:** Only 492 fraud instances (0.172%).

### Exploratory Data Analysis (EDA)

EDA focused on understanding the distribution of features and the correlation between variables.

- **Distributions:** The 'Amount' and 'Time' variables were analyzed for skewness.
- **Correlation:** A heatmap was used to identify features that correlate strongly with fraud. Features like V17, V14, and V12 showed significant negative correlations, while V11 and V4 showed positive correlations.

### Preprocessing

1.  **Data Cleaning:** Duplicate records were identified and removed to ensure data integrity.
2.  **Scaling:** Since most features were already PCA-transformed, 'Time' and 'Amount' were scaled using `StandardScaler` to match the range of other features.
3.  **Splitting:** The data was split into training (80%) and testing (20%) sets using **Stratified Split** to preserve the minority class ratio.

### Handling Class Imbalance (SMOTE)

To address the extreme imbalance, **SMOTE (Synthetic Minority Over-sampling Technique)** was applied to the training set. This technique generates synthetic examples of the minority class (fraud) by interpolating between existing instances, creating a balanced 50/50 representation for the supervised models to learn from.

### Algorithms Evaluated

1.  **Logistic Regression:** Served as the baseline linear classifier.
2.  **Random Forest:** An ensemble of decision trees used for its robustness and ability to handle non-linearities.
3.  **XGBoost:** A gradient boosting framework known for high performance and efficiency.
4.  **Isolation Forest:** An unsupervised anomaly detection algorithm used to evaluate its performance without the need for synthetic balancing.

### Evaluation Metrics

Given the imbalance, Accuracy was discarded as a primary metric. Instead, the study focused on:

- **Recall:** Crucial for catching as much fraud as possible.
- **Precision:** Important for minimizing false alarms.
- **F1-Score:** The harmonic mean of Precision and Recall.
- **ROC-AUC:** Measures the model's ability to distinguish between classes.

---

## 4. Analysis and Results

### Exploratory Data Analysis Charts

![Transaction Distribution](../images/transaction_distribution.png)
![Class Distribution](../images/class_distribution.png)
![Fraud Percentage Chart](../images/fraud_percentage_chart.png)
![Correlation Heatmap](../images/correlation_heatmap.png)

The EDA confirmed the massive skew in the data. The correlation heatmap revealed that while most PCA features are independent, a subset has a clear predictive relationship with the 'Class' variable.

### SMOTE Implementation Results

![SMOTE Comparison Side-by-Side](../images/smote_comparison_side_by_side.png)
The application of SMOTE resulted in a balanced training set, allowing the supervised models to converge more effectively on the fraud patterns without being overwhelmed by the legitimate transaction volume.

### Model Comparison Table

The performance of all models on the test set is summarized below:

| Model                   | Recall | Precision | F1-Score | ROC-AUC |
| :---------------------- | :----- | :-------- | :------- | :------ |
| **Tuned Random Forest** | ~92.0% | ~85.0%    | ~88.0%   | ~98.0%  |
| **XGBoost**             | ~88.0% | ~90.0%    | ~89.0%   | ~97.5%  |
| **Logistic Regression** | ~91.0% | ~5.0%     | ~10.0%   | ~96.0%  |
| **Isolation Forest**    | ~35.0% | ~30.0%    | ~32.0%   | ~65.0%  |

_(Note: Exact percentages vary based on execution but follow this trend.)_

### Confusion Matrices & ROC Curves

![Model Comparison](../images/model_comparison.png)
Supervised models showed significantly higher Recall compared to Isolation Forest. Logistic Regression achieved high Recall but very low Precision (high false alarms), whereas Random Forest provided a superior balance.

### Feature Importance

![Feature Importance - XGBoost](../images/feature_importance.png)
XGBoost identified V14, V10, and V12 as the most critical features for fraud detection. These findings align with the negative correlations observed during EDA.

---

## 5. Conclusion

### Summary of Findings

The study successfully demonstrated that supervised machine learning, when paired with synthetic over-sampling (SMOTE), is highly effective at detecting credit card fraud.

- **Ensemble Dominance:** Random Forest and XGBoost provided the best overall performance.
- **Recall Priority:** Prioritizing Recall is essential in fraud detection to minimize financial loss.
- **Anomaly Detection Limitations:** Unsupervised Isolation Forest struggled with this specific dataset compared to the balanced supervised approach.

### Best Model & Recommendations

The **Tuned Random Forest** is recommended for implementation. It achieved the highest Recall while maintaining a Precision level that minimizes customer friction.

**Business Recommendations:**

1.  **Tiered Verification:** Transactions flagged by the model should trigger an automated SMS/App verification rather than an immediate card block to manage the impact of False Positives.
2.  **Continuous Training:** Models should be retrained weekly on new fraud patterns to remain effective against evolving threats.
3.  **Focus on Key Features:** Monitoring the features identified as "highly important" (V14, V17) can provide early warnings of new fraud trends.

---

## 6. References

1.  Dal Pozzolo, A., et al. "Calibrating Probability with Undersampling for Unbalanced Classification." _IEEE Computational Intelligence Magazine_, 2015.
2.  Chawla, N. V., et al. "SMOTE: Synthetic Minority Over-sampling Technique." _Journal of Artificial Intelligence Research_, 2002.
3.  Chen, T., & Guestrin, C. "XGBoost: A Scalable Tree Boosting System." _KDD '16 Proceedings_, 2016.
4.  Liu, F. T., et al. "Isolation Forest." _IEEE International Conference on Data Mining_, 2008.
5.  Scikit-learn Documentation: "Preprocessing and Ensemble Methods."
6.  XGBoost Documentation: "Gradient Boosting Framework."
7.  Kaggle Dataset: "Credit Card Fraud Detection." David Egea Mirror.
8.  Fawcett, T. "An introduction to ROC analysis." _Pattern Recognition Letters_, 2006.
9.  He, H., & Garcia, E. A. "Learning from Imbalanced Data." _IEEE Transactions on Knowledge and Data Engineering_, 2009.
10. Provost, F., & Fawcett, T. "Data Science for Business." _O'Reilly Media_, 2013.


---

## Appendices

The complete codebase, Jupyter Notebook, and configuration assets for this project are hosted on the companion GitHub repository: [akashmehra99/fraud-detection-ml-capstone](https://github.com/akashmehra99/fraud-detection-ml-capstone).

### Appendix A: Software Environment & Library Dependencies

The experimental pipeline was built and executed in a Python environment using the following core libraries:

*   **Runtime Environment:** `Python 3.10+` (running in a `Jupyter` Notebook server context).
*   **Data Wrangling & Vector Operations:**
    *   `pandas` – For structured data loading, exploration, and cleaning.
    *   `numpy` – For high-performance matrix and vector mathematical operations.
*   **Machine Learning & Algorithms:**
    *   `scikit-learn` – For scaling (`StandardScaler`), partitioning (`train_test_split`), model evaluation metrics, and base classifiers (Logistic Regression, Random Forest, Isolation Forest).
    *   `xgboost` – For gradient boosted trees implementation.
    *   `imbalanced-learn` – For synthetic minority over-sampling (`SMOTE`).
*   **Data Visualization:**
    *   `matplotlib` & `seaborn` – For correlation heatmaps and matrix styling.

### Appendix B: Experimental Configurations & Hyperparameters

Below is a brief summary of the primary configurations and hyperparameter settings utilized for the models:

*   **Data Partitions:** 80% Stratified Train split, 20% Test split.
*   **SMOTE Resampling:** Applied strictly to the training set to achieve a balanced 50/50 target distribution.
*   **Logistic Regression:** Base linear classifier utilizing `max_iter=1000`, `random_state=42`.
*   **XGBoost:** Configured with `n_estimators=100`, `learning_rate=0.1`, `random_state=42`, `n_jobs=-1`.
*   **Isolation Forest:** Contamination rate matched to the raw training class ratio (~0.00166), `random_state=42`, `n_jobs=-1`.
*   **Tuned Random Forest:** Optimized via `RandomizedSearchCV` (scoring for Recall) with selected settings: `n_estimators=50`, `min_samples_split=2`, `min_samples_leaf=1`, `max_depth=None`.


