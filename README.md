# Multi-Model Classification & Comparative Analysis
## Web Phishing Detection

### 1. Project Overview

This project focuses on detecting phishing websites using machine learning classification algorithms.

The objective is to train and compare multiple classification models to determine how effectively they distinguish between phishing and legitimate websites.

This project is developed as part of the Programming for AI (PAI) semester project.

### 2. Dataset

**Web Page Phishing Detection Dataset**

Source: [Kaggle – Web Page Phishing Detection Dataset](https://www.kaggle.com/datasets/shashwatwork/web-page-phishing-detection-dataset)

The dataset contains:
- 11,430 website records.
- 87 engineered features.
- Two classes: phishing and legitimate.

The dataset CSV file (`dataset_phishing.csv`) should be placed inside the `data/` folder.

### 3. Machine Learning Models

The project implements and compares four classification algorithms:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree Classifier
4. Random Forest Classifier

The comparison includes different K values for KNN and scaled versus unscaled Logistic Regression.

### 4. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

### 5. Project Structure

```text
PAI-Semester-Project/
│
├── data/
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
│   └── figures/
│
├── report/
│   └── Project_Report.md
│
├── main.py
├── README.md
├── requirements.txt
└── .gitignore
```

### 6. Installation

Clone the repository and open its folder in VS Code.

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the required libraries:

```powershell
python -m pip install -r requirements.txt
```

Download `dataset_phishing.csv` from the Kaggle dataset link above and place it inside the `data/` directory.

### 7. Running the Project

Run the main execution script:

```powershell
python main.py
```

The demonstration notebook is available in:

```text
notebooks/demo_notebook.ipynb
```

### 8. Evaluation and Comparison

The classifiers will be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The final analysis will compare model performance, discuss overfitting and underfitting, and identify the most suitable classifier for the phishing detection task.

### 9. Project Team

- Team Member 1: [Your Name]
- Team Member 2: [Friend's Name]

### 10. Academic Context

Programming for AI (PAI) – Semester Project

**Project Title:** Multi-Model Classification & Comparative Analysis
