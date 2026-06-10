# Project Nova
### Fair, Explainable, and Responsible AI-Powered Credit Scoring System

Project Nova is an end-to-end machine learning platform designed to deliver accurate, transparent, and fair credit scoring decisions. The project combines predictive modeling, fairness evaluation, and explainable AI techniques to build a responsible decision-making system suitable for real-world financial applications.

Developed as part of **GrabHack 2025**, Project Nova demonstrates how machine learning models can be deployed while maintaining transparency, accountability, and bias awareness.

---

## Problem Statement

Traditional credit scoring systems often operate as black boxes, making it difficult to understand:

- Why a particular decision was made
- Whether the model is biased toward certain groups
- How trustworthy the prediction is

Project Nova addresses these challenges by integrating:

✅ Predictive Machine Learning  
✅ Fairness Evaluation  
✅ Explainable AI (XAI)  
✅ API-based Deployment

---

# Features

## Credit Risk Prediction

Train and evaluate multiple machine learning models for creditworthiness assessment.

Supported Models:

- Logistic Regression
- Random Forest Classifier

Capabilities:

- Data preprocessing
- Feature engineering
- Model training
- Performance evaluation
- Model persistence

---

## Fairness & Bias Analysis

Responsible AI is a core component of Project Nova.

The system includes tools to:

- Detect potential bias across demographic groups
- Evaluate fairness metrics
- Compare model behavior among different populations
- Support ethical AI decision-making

Fairness analysis helps ensure that predictions are not unintentionally discriminatory.

---

## Explainable AI (XAI)

Project Nova provides transparent model explanations using:

### SHAP

Used for:

- Global feature importance
- Individual prediction explanations
- Feature contribution visualization

### LIME

Used for:

- Local explanations
- Instance-level interpretation
- Human-readable decision reasoning

This enables users to understand **why** a prediction was made rather than simply receiving a score.

---

## FastAPI Deployment

The project includes a production-ready API built with FastAPI.

Features:

- RESTful endpoints
- Real-time predictions
- Interactive API documentation
- Easy integration with external applications

---

## Automated Testing

Includes automated tests for:

- Data processing
- Model functionality
- API components
- Pipeline validation

Ensuring reliability and reproducibility.

---

# Project Architecture

```text
Project_Nova_GrabHack2025/
│
├── config/
│
├── data/
│   └── raw/
│       └── simulated_grab_partners.csv
│
├── models/
│   └── trained_models/
│       ├── LogisticRegression_model.pkl
│       ├── RandomForest_model.pkl
│       └── data_processor.pkl
│
├── scripts/
│   ├── train_all_models.py
│   └── evaluate_fairness.py
│
├── src/
│   ├── api/
│   │   └── app.py
│   │
│   ├── data/
│   ├── fairness/
│   ├── explainability/
│   └── models/
│
├── tests/
│
├── ProjectNova_Exploration.ipynb
├── requirements.txt
└── README.md
```

---

# Tech Stack

### Machine Learning

- Scikit-Learn
- NumPy
- Pandas

### Explainability

- SHAP
- LIME

### API

- FastAPI
- Uvicorn

### Testing

- PyTest

### Utilities

- Joblib
- YAML

---

# Installation

## 1. Clone Repository

```bash
git clone https://github.com/<your-username>/Project-Nova.git
cd Project-Nova
```

## 2. Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / macOS

```bash
python -m venv venv
source venv/bin/activate
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Running the Project

## Option 1: Launch API Server

Start the FastAPI application:

```bash
uvicorn src.api.app:app --reload
```

Server URL:

```text
http://127.0.0.1:8000
```

Interactive API Documentation:

```text
http://127.0.0.1:8000/docs
```

---

## Option 2: Explore via Notebook

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
ProjectNova_Exploration.ipynb
```

The notebook contains:

- Data exploration
- Model training
- Evaluation
- Fairness analysis
- Explainability experiments

---

# Training Models

To retrain all machine learning models:

```bash
python scripts/train_all_models.py
```

Generated artifacts are stored in:

```text
models/trained_models/
```

Including:

- LogisticRegression_model.pkl
- RandomForest_model.pkl
- data_processor.pkl

---

# Running Fairness Evaluation

Evaluate fairness metrics and bias indicators:

```bash
python scripts/evaluate_fairness.py
```

This script helps assess:

- Demographic fairness
- Group-level performance differences
- Potential model bias

---

# Explainability

## SHAP Explanations

Generate:

- Global feature importance
- Prediction breakdowns
- Feature contribution analysis

## LIME Explanations

Generate:

- Local explanations
- Sample-specific reasoning
- Human-interpretable insights

These methods help stakeholders understand and trust model predictions.

---

# Running Tests

Execute all tests:

```bash
pytest
```

or

```bash
pytest tests/
```

---

# Typical Workflow

```text
Load Data
    ↓
Preprocess Features
    ↓
Train Models
    ↓
Evaluate Performance
    ↓
Assess Fairness
    ↓
Generate Explanations
    ↓
Deploy API
    ↓
Serve Predictions
```

---

# Why Project Nova?

Project Nova is built around the principle that AI systems used in financial decision-making should be:

- Accurate
- Transparent
- Fair
- Explainable
- Accountable

By combining predictive modeling with fairness and explainability techniques, the project demonstrates a practical framework for responsible AI deployment.

---

# Future Enhancements

- Real-time monitoring dashboard
- Fairness-aware model optimization
- Advanced ensemble learning
- Continuous model retraining
- Cloud-native deployment
- CI/CD integration
- Interactive analytics dashboard

---

# Author

**Arnavv Agnihotri**

### Connect

- GitHub: https://github.com/arnavvag
- LinkedIn: https://linkedin.com/in/arnavvag
- Email: arnavvagnihotri06@gmail.com

---