# GitHub Issue resolution predictor

A machine learning project that predicts whether a GitHub issue will be closed within 7 days of its creation.

## Problem Statement

GitHub repositories receive many issues, but maintainers need to understand which issues are likely to be resolved quickly.

This project uses issue titles, descriptions, and creation-time features to predict the likelihood of closure within 7 days.

## App link
https://gith-issue-resolution-predictor.streamlit.app/

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- TF-IDF
- Logistic Regression
- Streamlit

## Model Performance

The model was evaluated on a chronological test set.

| Metric | Score |
|---|---:|
| PR-AUC | 0.2494 |
| F1-score | 0.2105 |
| Accuracy | 0.90 |
| Precision (positive class) | 0.34 |
| Recall (positive class) | 0.15 |

- Model: Logistic Regression
- Text features: TF-IDF
- Structured features: 7 engineered features
- Decision threshold: 0.55

Note : The dataset is imbalanced, with approximately 8.6% positive cases in the test set. PR-AUC is therefore more informative than accuracy alone.

## Project Structure

```text
github-issue-intelligence/
├── app/
│   └── app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   └── issue_classifier.pkl
├── scripts/
│   ├── 01_data_collection.py
│   ├── 02_eda.py
│   ├── 03_preprocessing.py
│   ├── 04_feature_engineering.py
│   ├── 05_model_training.py
│   └── 06_evaluation.py
├── requirements.txt
├── .gitignore
└── README.md



## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/praneethkandhi/github-issue-intelligence.git
cd github-issue-intelligence

2. Create a virtual environment
python -m venv .venv

3. Activate the environment
.venv\Scripts\activate

4. Install dependencies
pip install -r requirements.txt

5. Run the Streamlit application
python -m streamlit run app/app.py

The application will open in your browser
