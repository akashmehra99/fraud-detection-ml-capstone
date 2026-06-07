# Credit Card Fraud Detection - MSc Capstone Project

## Project Overview
This project performs a comparative analysis of various Machine Learning classifiers and Anomaly Detection techniques to detect fraudulent credit card transactions. 

**Title:** Comparative Analysis of Machine Learning Classifiers and Anomaly Detection Techniques for Credit Card Fraud Detection

## Dataset
The project uses the Credit Card Fraud Detection dataset, available on [Hugging Face](https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection/resolve/main/creditcard.csv?download=true) (and originally on Kaggle).
- **Total Transactions:** 284,807
- **Fraud Transactions:** 492
- **Class Imbalance:** ~0.172%

## Project Structure
- `data/`: Contains the `creditcard.csv` dataset.
- `notebook/`: Contains the `Fraud_Detection_Capstone.ipynb` Jupyter Notebook.
- `report/`: Contains the final academic report and drafts.
- `images/`: Stores visualizations generated during analysis.
- `requirements.txt`: List of Python dependencies.

## Setup Instructions
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the dataset from the link above and place `creditcard.csv` in the `data/` folder (The script automatically handles this if run via CLI).
3. Run the Jupyter Notebook:
   ```bash
   jupyter notebook notebook/Fraud_Detection_Capstone.ipynb
   ```

## Author
MSc Data Science Student
