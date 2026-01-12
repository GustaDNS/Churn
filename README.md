# 📉 End-to-End Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-App-ff4b4b?style=for-the-badge&logo=streamlit)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline-orange?style=for-the-badge&logo=scikit-learn)
![Status](https://img.shields.io/badge/Status-Completed-success?style=for-the-badge)

## 📖 Project Overview

This project is a complete **End-to-End Machine Learning solution** designed to predict customer churn (cancellation) for a telecommunications company. 

Churn prediction is critical for business sustainability. Identifying high-risk customers allows the Customer Success team to intervene proactively with retention campaigns, thereby reducing revenue loss.

**Key Features:**
* **Production-Ready Structure:** Organized using the Cookiecutter Data Science standards.
* **Modular Code:** Logic separated into Data, Features, and Models modules.
* **Robust Pipelines:** Uses Scikit-Learn `Pipeline` and `ColumnTransformer` to ensure training/serving consistency.
* **Automated Workflow:** A `Makefile` automates the entire lifecycle (ETL → Train → Test).
* **Unit Testing:** Core logic tested using `pytest`.
* **Interactive Web App:** A user-friendly interface built with Streamlit for real-time predictions.

---

## 🏗️ Project Structure

The directory is organized to separate artifacts (data/models) from source code, ensuring scalability.

```text
churn_prediction_project/
├── data/                  # Data artifacts (Raw & Processed)
├── models/                # Serialized models (.pkl)
├── reports/               # Generated analysis (metrics, plots)
├── src/                   # Source code (The "Brain" of the project)
│   ├── data/              # Scripts to generate/load data
│   ├── features/          # Feature engineering logic (Pipelines)
│   ├── models/            # Training scripts
│   └── visualization/     # Plotting scripts
├── tests/                 # Unit tests for the pipeline
├── webapp/                # Streamlit Application
├── Makefile               # Task automation
├── params.yaml            # Configuration file (Hyperparameters, paths)
├── requirements.txt       # Python dependencies
└── setup.py               # Makes the project pip-installable
```

# 🚀 Getting Started

1. Clone the Repository
```bash
git clone [https://github.com/GustaDNS/churn.git](https://github.com/GustaDNS/churn.git)
cd churn
```
2. Install Dependencies
It is recommended to use a virtual environment.
# Install requirements
```bash
pip install -r requirements.txt
pip install -e .
```
## ⚡ Usage (The Easy Way)

This project uses a `Makefile` to automate routine tasks. You don't need to remember complex Python commands.

### 📌 Available Commands

| Task | Command | Description |
| :--- | :--- | :--- |
| **Generate Data** | `make data` | Creates the synthetic dataset in `data/raw`. |
| **Train Model** | `make train` | Preprocesses data, trains the model, and saves the `.pkl`. |
| **Test Logic** | `make test` | Runs unit tests using `pytest`. |
| **Generate Plots** | `make viz` | Creates correlation matrices and plots in `reports/figures`. |
| **Run App** | `make run` | Launches the Streamlit Web App. |
| **Clean Up** | `make clean` | Removes cached files and artifacts. |

### ▶️ Manual Execution Sequence
```bash
make data
make train
make viz
make test
make run
```

## 📊 Model Performance

Since churn is an **imbalanced problem** (fewer people cancel than stay), Accuracy is not a reliable metric. We optimized the model for **Recall** to minimize False Negatives (missing a customer who is about to leave).

* **Algorithm:** Random Forest Classifier (with class weight adjustment).
* **Handling Imbalance:** `class_weight='balanced'` strategy used inside the pipeline.

**Current Metrics (Test Set):**

```json
{
    "Recall": "0.78",
    "F1-Score": "0.65"
}
```

## 🖥️ Web Application Demo

The Streamlit app loads the trained pipeline and allows business users to simulate customer scenarios.

### 🔢 Inputs
* **Contract Type**
* **Tenure** (Months)
* **Monthly Charges** ($)
* **Demographics** (Gender, Seniority, etc.)

### 📤 Outputs
* **Churn Probability** (%)
* **Risk Level** (High / Low)

---

## 🛠️ Tech Stack

| Category | Technologies |
| :--- | :--- |
| **Language** | Python 3.9+ |
| **Machine Learning** | Scikit-Learn, Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Web Framework** | Streamlit |
| **Testing** | Pytest |
| **Environment** | Virtualenv, Pip |

---

## 👨‍💻 Author

**Gustavo D. Siqueira**

*Data Scientist | Python Developer*

Developed as a Portfolio Project to demonstrate End-to-End Data Science capabilities.
