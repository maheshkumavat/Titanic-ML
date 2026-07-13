# Titanic Survival Prediction System (Titanic-ML)

[![Streamlit App](https://static.streamlit.io/badge-svg.svg)](https://share.streamlit.io)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-quality, end-to-end Machine Learning system that predicts passenger survival on the Titanic. The project features a robust CLI machine learning pipeline and a state-of-the-art, premium SaaS-style Streamlit web application designed with a dark/light interface, interactive Plotly visualizations, SHAP explainability, hyperparameter tuning, and automated PDF report generation.

---

## 📖 Project Overview

This repository hosts a complete data science workspace designed to handle the official Kaggle Titanic dataset. By utilizing clean software engineering practices (modular OOP code, standard logger, exception handling, data sanitization, IQR outlier boundary enforcement, and cross-validation pipelines), it translates raw passenger logs into actionable, explainable insights.

The frontend has been built to look like a premium SaaS dashboard (similar to Linear, Vercel, and Stripe) rather than a generic template. It works out-of-the-box locally and on **Streamlit Community Cloud** with automated model training and directory creation.

---

## ✨ Features

- **Enterprise-Grade UI**: A handcrafted SaaS-style dashboard with a fixed top navigation bar, collapsible menu, responsive 1400px maximum width layout, and custom light/dark theme.
- **Auto-Pipeline Orchestration**: The web application automatically detects the presence of datasets and models. If a dataset is present but the model isn't trained yet, it trains the pipeline from scratch on startup.
- **Single Passenger Prediction**: A clean form with sections for Passenger, Travel, and Ticket information, combined with a probability gauge and SHAP waterfall/contribution chart to explain *why* the prediction was made.
- **Bulk CSV Upload**: Predict survival for thousands of passengers at once, review results, and download fully-formatted Kaggle submission CSV files.
- **Model Leaderboard & Radar Chart**: Detailed comparison of 5 machine learning algorithms across Accuracy, Precision, Recall, F1-Score, and ROC AUC, complete with training and prediction latency.
- **Hyperparameter Tuning**: Perform GridSearchCV directly in the UI for Random Forest, Decision Tree, and K-Nearest Neighbors with CV metrics and parameter inspection.
- **Evaluation Analytics**: Interactive Confusion Matrix, ROC Curve, and Precision-Recall Curve.
- **Feature Importance Tabs**: Explore model feature importance, sample SHAP importance, and Permutation feature importance.
- **PDF Report Generator**: Export automated, formatted PDF reports of model evaluations and prediction summaries using ReportLab.
- **Production Logs**: Daily rolling logs generated in `logs/` to track app state and debug prediction workflows.

---

## 📸 Screenshots

*(Add your deployment screenshots here)*

<p align="center">
  <img src="https://raw.githubusercontent.com/your-username/Titanic-ML/main/outputs/roc_curve.png" width="45%" />
  <img src="https://raw.githubusercontent.com/your-username/Titanic-ML/main/outputs/confusion_matrix.png" width="45%" />
</p>

---

## 📁 Project Structure

```
Titanic-ML/
│
├── .streamlit/
│   └── config.toml             # Streamlit theme & production server configuration
│
├── data/                       # Dataset directory (git-ignored files)
│   ├── train.csv               # Kaggle training data
│   └── test.csv                # Kaggle test data
│
├── models/                     # Trained estimators (git-ignored models)
│   ├── trained_model.pkl       # Best model saved by CLI app
│   └── pipeline.pkl            # Full pipeline state for web application
│
├── outputs/                    # Output reports and figures (git-ignored)
│   ├── submission.csv          # Submission prediction output
│   ├── confusion_matrix.png    # Evaluation plots
│   ├── roc_curve.png
│   ├── feature_importance.png
│   ├── model_evaluation_report.pdf # Formatted PDF reports
│   └── prediction_report.pdf
│
├── logs/                       # Rotating system logs (git-ignored)
│
├── src/                        # Modular source code
│   ├── __init__.py             # Namespace exports
│   ├── preprocessing.py         # Imputation, outlier handling, categorical encoding
│   ├── feature_engineering.py   # Family sizing, Title extraction, FarePerPerson
│   ├── visualization.py         # Matplotlib and Seaborn figures
│   ├── model_training.py        # Estimator selection and cross validation
│   ├── evaluation.py            # Classification metrics and evaluation
│   ├── prediction.py            # Serializing predictions and file writing
│   ├── pipeline_manager.py      # Unified manager for Web App orchestration
│   ├── explainability.py        # SHAP Tree, Linear, and Kernel Explainers
│   ├── hyperparameter_tuning.py # GridSearchCV optimization wrapper
│   ├── logger.py                # Logging configuration
│   └── report_generator.py      # ReportLab PDF design and layout
│
├── app.py                      # CLI Pipeline Entrypoint
├── streamlit_app.py            # Streamlit Dashboard App Entrypoint
├── requirements.txt            # Python Dependencies
├── .gitignore                  # GitHub ignore configuration
└── README.md                   # Documentation
```

---

## 📊 Dataset

The system is designed to work with the official **Titanic: Machine Learning from Disaster** dataset from Kaggle. 

1. Download the dataset from: [Kaggle Titanic Competition](https://www.kaggle.com/competitions/titanic/data)
2. Save both files inside the `data/` folder:
   - `data/train.csv` (891 rows)
   - `data/test.csv` (418 rows)

*If files are missing on startup, both the command-line and web application interfaces will display a user-friendly alert with setup instructions.*

---

## 🛠️ Installation

### Prerequisites

- [Miniconda / Anaconda](https://docs.conda.io/en/latest/miniconda.html)
- Python 3.11+

### Local Setup

**Step 1. Clone the repository:**
```bash
git clone https://github.com/your-username/Titanic-ML.git
cd Titanic-ML
```

**Step 2. Create and activate a clean Conda environment:**
```bash
conda create -n titanic python=3.11
conda activate titanic
```

**Step 3. Install required packages:**
```bash
pip install -r requirements.txt
```

**Step 4. Download and place the dataset:**
Ensure `train.csv` and `test.csv` are placed in the `data/` directory.

---

## 🚀 Local Run

### Option A: Running the CLI Pipeline
```bash
python app.py
```
This runs the training process, evaluates the classifiers, creates evaluation plots in `outputs/`, and saves the model objects to `models/`.

### Option B: Running the Streamlit Web Application
```bash
streamlit run streamlit_app.py
```
Open `http://localhost:8501` to use the interactive dashboard.

---

## ☁️ Deployment

This project is configured to run out-of-the-box on **Streamlit Community Cloud** directly from your GitHub repository.

### Streamlit Community Cloud Instructions
1. Push this project to your GitHub repository (the `.gitignore` is pre-configured to keep heavy `.pkl` binaries, logs, and outputs out of your commit history).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and log in with your GitHub account.
3. Click **New App**, select your repository, branch (`main`), and set the main file path to `streamlit_app.py`.
4. Click **Deploy**. Streamlit Cloud will parse `requirements.txt`, install all libraries, and spin up the dashboard.
5. *Note: If you do not commit `train.csv` and `test.csv` to GitHub (which is recommended for dataset compliance), the dashboard will display a clean status card letting you know where to place the datasets. To deploy with datasets pre-installed, you can upload them to your repository under `data/` or configure the dataset path.*

---

## 🧠 Machine Learning Algorithms

The pipeline trains and evaluates the following estimators using 5-fold cross-validation:

| Estimator | Preprocessing & Pipeline Steps |
|---|---|
| **Random Forest** | 200 estimators, max depth of 8, max features using sqrt. |
| **Decision Tree** | Max depth of 6, split constraints (min 10 samples). |
| **K-Nearest Neighbors** | $k=7$ neighbors, standardized with a `StandardScaler`. |
| **Logistic Regression** | L2 regularized, maximum iterations set to 1000, scaled. |
| **Linear Regression** | Simple baseline for output clipping demonstration. |

The pipeline manager automatically selects the classifier with the highest cross-validation score for serving single and bulk predictions.

---

## 🎯 Future Scope

- **Gradient Boosting Integration**: Add XGBoost and LightGBM models into the training pipeline.
- **Optuna Optimization**: Replace GridSearch with Bayesian Optimization using Optuna for faster, more intelligent tuning.
- **SHAP Interaction Plots**: Enable interactive dependency and interaction visualizations in the UI.
- **API Endpoint**: Serve the model using FastAPI to make predictions available via standard HTTP requests.
- **Docker Containerization**: Build a multi-stage Dockerfile for containerized cloud deployment.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
