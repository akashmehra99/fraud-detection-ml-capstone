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
