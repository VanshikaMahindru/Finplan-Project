# FinPlan India - Personal Financial Advisor Project

FinPlan India is an ML-powered financial advisory system that helps users understand their financial condition and discover government schemes they are eligible for.

The system combines Machine Learning with a rule-based recommendation engine to provide personalized financial guidance and accurate scheme recommendations.

---

# Features

## Financial Analysis
- Predicts user risk level (Low / Medium / High)
- Generates confidence scores
- Classifies users into financial categories
- Provides personalized financial advice

## Government Scheme Recommendation
Recommends schemes based on:
- State
- Gender
- Religion
- Category/Caste
- Age
- Disability status

## Disability Support
- Dedicated PwD support
- Disability type filtering
- PwD-specific scheme recommendations

## Smart Filtering Engine
The rule engine filters schemes using:
- State eligibility
- Gender restrictions
- Religion/category rules
- Minimum age
- Income limits
- Disability relevance

Additional scoring bonuses are applied for:
- Matching occupation
- Higher financial benefits
- Disability-specific schemes

---

# Dataset

The project uses `schemes_mod.csv`, containing 3,400+ Indian government schemes.

Key improvements:
- Numeric age filtering
- Numeric income ceilings
- Numeric financial benefits
- Improved disability categorization

---

# Wizard Flow

1. Personal Details  
2. Background and Community  
3. Income and Occupation  
4. Expenses and Housing  
5. Insurance Details  
6. Investments and Goals  
7. Retirement Planning  

---

# Tech Stack

- Python
- Flask
- Scikit-learn
- HTML/CSS/JavaScript
- CSV-based Government Scheme Database

---

# Project Structure

```bash
se_pbl/

|-- app.py
|-- predict.py
|-- rule_engine.py
|-- preprocess.py
|-- train.py
|-- requirements.txt
|
|-- models/
|
|-- data/
|   |-- schemes_mod.csv
|   |-- financial_data.csv
|
|-- templates/
    |-- index.html
```

---

# Installation

```bash
pip install -r requirements.txt
python app.py
```

Open in browser:

```bash
http://127.0.0.1:5000
```

---

# ML Models Used

- Random Forest Classifier
- Decision Tree Classifier

---

