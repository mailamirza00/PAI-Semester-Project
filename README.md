# Multi-Model Classification & Comparative Analysis Across Three Datasets

## 1. Project Overview

This project implements and compares multiple machine learning classification algorithms across three different datasets.

The objective is to apply classification techniques to three real-world problems:

1. Network Intrusion Detection
2. Web Phishing Detection
3. Android Malware Detection

The project uses Object-Oriented Programming (OOP) and Python machine learning libraries to perform data loading, preprocessing, exploratory data analysis, model training, evaluation, and comparative analysis.

## 2. Datasets and Classification Tasks

### Dataset 1: Network Intrusion Detection

**Dataset:** CSE-CIC-IDS2018

**Source:** [Kaggle – IDS Intrusion CSVs](https://www.kaggle.com/datasets/solarmainframe/ids-intrusion-csv)

**Classification task:**
Build a network traffic classification system that identifies benign and malicious traffic or classifies traffic into attack categories.

The selected daily CSV file(s) will be used for binary or multiclass classification, according to the chosen task.

### Dataset 2: Web Phishing Detection

**Dataset:** Web Page Phishing Detection Dataset

**Source:** [Kaggle – Web Page Phishing Detection](https://www.kaggle.com/datasets/shashwatwork/web-page-phishing-detection-dataset)

**Classification task:**
Build a phishing detection filter that identifies deceptive websites before users enter sensitive information.

**Target classes:**
- Phishing
- Legitimate

The dataset contains 11,430 website records and 87 engineered features.

### Dataset 3: Android Malware Detection

**Dataset:** Android Malware Dataset for Machine Learning

**Source:** [Kaggle – Android Malware Dataset](https://www.kaggle.com/datasets/shashwatwork/android-malware-dataset-for-machine-learning)

**Classification task:**
Build an application pre-screening classifier that identifies suspicious Android applications based on static code and manifest attributes.

**Target classes:**
- Malware
- Benign

The dataset contains 15,036 Android applications and 215 static features.

## 3. Machine Learning Models

Four classification algorithms will be implemented and evaluated on each dataset:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree Classifier
4. Random Forest Classifier

Additional experiments include:
- Logistic Regression with and without feature scaling.
- KNN with at least two different values of k.
- Decision Tree depth and overfitting analysis.
- Random Forest comparison against a single Decision Tree.

## 4. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## 5. Evaluation Metrics

Each model will be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The project will include individual dataset comparisons and an overall comparative analysis.

## 6. Project Structure

```text
PAI-Semester-Project/
│
├── data/
│   ├── network_intrusion/
│   ├── phishing/
│   └── android_malware/
│
├── src/
│   ├── __init__.py
│   ├── data_manager.py
│   ├── visualizer.py
│   └── model_benchmark.py
│
├── notebooks/
│   └── demo_notebook.ipynb
│
├── outputs/
│   ├── figures/
│   └── results/
│
├── report/
│   └── Project_Report.md
│
├── main.py
├── README.md
├── requirements.txt
└── .gitignore
```

## 7. Installation

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the required libraries:

```powershell
python -m pip install -r requirements.txt
```

Download the three datasets from their respective Kaggle sources and place the CSV files in their corresponding folders under `data/`.

The exact file names and required target columns will be verified before running the project.

## 8. Running the Project

Run the main execution script:

```powershell
python main.py
```

The demonstration notebook is available in:

```text
notebooks/demo_notebook.ipynb
```

## 9. Project Deliverables

- Modular Python source files.
- Dataset inspection and preprocessing.
- Exploratory data analysis visualizations.
- Four classification models applied to all three datasets.
- Model evaluation and comparison tables.
- Confusion matrices and diagnostic plots.
- Demonstration Jupyter Notebook.
- Comparative project report.

## 10. Project Team

- Team Member 1: Maila Mirza
- Team Member 2: Uswa Abdullah

**Course:** Programming for AI (PAI)

**Project:** Semester Project
