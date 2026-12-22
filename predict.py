import numpy as np
import pickle
import os

_models = {}

def _load_models():
    global _models
    if _models: return _models
    base = os.path.dirname(os.path.abspath(__file__))
    md   = os.path.join(base, "models")
    with open(os.path.join(md, "rf_risk_model.pkl"), "rb") as f: _models["rf_risk"]  = pickle.load(f)
    with open(os.path.join(md, "rf_cat_model.pkl"), "rb") as f: _models["rf_cat"]   = pickle.load(f)
    with open(os.path.join(md, "le_risk.pkl"), "rb") as f: _models["le_risk"]  = pickle.load(f)
    with open(os.path.join(md, "le_cat.pkl"), "rb") as f: _models["le_cat"]   = pickle.load(f)
    with open(os.path.join(md, "label_encoders.pkl"), "rb") as f: _models["encoders"] = pickle.load(f)
    with open(os.path.join(md, "feature_columns.pkl"), "rb") as f: _models["features"] = pickle.load(f)
    return _models

def _safe_encode(encoder, value, default=0):
    try:
        return encoder.transform([str(value)])[0]
    except Exception:
        return default

def normalize_payment(amount, frequency="monthly"):
    freq = str(frequency).lower()
    amount = float(amount)
    if freq in ("yearly","annual","annually"): 
        return amount / 12
    if freq == "quarterly":                    
        return amount / 3
    if freq in ("half-yearly","semi-annual"):  
        return amount / 6
    if freq == "weekly":                       
        return amount * 52 / 12
    return amount

def build_feature_vector(user_input: dict):
    import pandas as _pd
    m = _load_models()
    income = float(user_input.get("income_monthly", user_input.get("income", 0)))
    dependents = int(user_input.get("dependents", 0))
    num_children = int(user_input.get("num_children", 0))
    loan_rep = float(user_input.get("loan_repayment", 0))
    insurance = float(user_input.get("total_insurance_monthly", 0))
    rent  = float(user_input.get("rent", 0))
    groceries = float(user_input.get("groceries", 0))
    transport = float(user_input.get("transport", 0))
    healthcare = float(user_input.get("healthcare", 0))
    education = float(user_input.get("education", 0))
    age = int(user_input.get("age", 30))

    total_expenses = rent + loan_rep + insurance + groceries + transport + healthcare + education
    dti = min(loan_rep / income, 1.0) if income > 0 else 0
    savings_cap = max(0, (income - total_expenses) / income) if income > 0 else 0
    expense_ratio = min(total_expenses / income, 2.0) if income > 0 else 0
    dep_burden = dependents + num_children * 0.5
    housing_ratio = min(rent / income, 1.0) if income > 0 else 0

    enc = m["encoders"]
    def se(key, val): return _safe_encode(enc.get(key, list(enc.values())[0]), val, 0)

    occ_raw = str(user_input.get("occupation", "Salaried"))
    occ_map = {
        "Farmer": "Self_Employed",
        "Fisherman": "Self_Employed",
        "Labour": "Self_Employed",
        "Artisan": "Self_Employed",
        "Student": "Salaried",
        "Entrepreneur":"Business",
    }
    occ_for_model = occ_map.get(occ_raw, occ_raw)

    feature_map = {
        "Income": income,
        "Age": age,
        "Dependents": dependents,
        "Num_Children": num_children,
        "Loan_Repayment": loan_rep,
        "Insurance": insurance,
        "Rent": rent,
        "Groceries": groceries,
        "Transport": transport,
        "Healthcare": healthcare,
        "Education": education,
        "Debt_to_Income_Ratio": dti,
        "Savings_Capacity": savings_cap,
        "Expense_Ratio": expense_ratio,
        "Dependent_Burden": dep_burden,
        "Housing_Cost_Ratio": housing_ratio,
        "Has_Business_Plan": int(user_input.get("has_business_plan", 0)),
        "Has_Retirement_Plan": int(user_input.get("has_retirement_plan", 0)),
        "Marital_Status_enc": se("Marital_Status", user_input.get("marital_status","Single")),
        "Housing_Status_enc": se("Housing_Status", user_input.get("housing_status","Rent")),
        "Occupation_enc": se("Occupation", occ_for_model),
        "City_Tier_enc": se("City_Tier", user_input.get("city_tier","Tier_2")),
        "Current_Investments_enc": se("Current_Investments", user_input.get("primary_investment","None")),
        "State_enc": se("State", user_input.get("state","Other")),
        "Community_enc": se("Community", user_input.get("community","all")),
        "Religion_enc": se("Religion",  user_input.get("religion","any")),
    }

    features = m["features"]
    vec = _pd.DataFrame([{f: feature_map.get(f, 0) for f in features}])
    return vec


def predict(user_input: dict) -> dict:
    from rule_engine import get_recommendations, validate_user_input

    income_monthly = normalize_payment(
        user_input.get("income", 0), user_input.get("income_frequency", "monthly")
    )

    life_freq   = user_input.get("life_insurance_frequency", "monthly")
    health_freq = user_input.get("health_insurance_frequency", "monthly")
    car_freq    = user_input.get("car_insurance_frequency", "monthly")

    life_prem_m   = normalize_payment(user_input.get("life_insurance_premium", 0),   life_freq)   if user_input.get("has_life_insurance")   else 0.0
    health_prem_m = normalize_payment(user_input.get("health_insurance_premium", 0), health_freq) if user_input.get("has_health_insurance") else 0.0
    car_prem_m    = normalize_payment(user_input.get("car_insurance_premium", 0),    car_freq)    if user_input.get("has_car_insurance")    else 0.0
    total_ins_m   = life_prem_m + health_prem_m + car_prem_m

    inv_types = user_input.get("investments_list", [])
    inv_amounts = user_input.get("investment_amounts", {})
    inv_frequencies = user_input.get("investment_frequencies", {})

    inv_breakdown = {}
    total_inv_m = 0.0
    for inv_type in inv_types:
        raw_amt  = float(inv_amounts.get(inv_type, 0))
        freq  = inv_frequencies.get(inv_type, "monthly")
        monthly  = normalize_payment(raw_amt, freq)
        inv_breakdown[inv_type.replace("_", " ")] = monthly
        total_inv_m += monthly

    primary_investment = inv_types[0] if inv_types else "None"

    enriched = {**user_input}
    enriched["income_monthly"] = income_monthly
    enriched["income"] = income_monthly
    enriched["life_insurance_premium_monthly"] = life_prem_m
    enriched["health_insurance_premium_monthly"] = health_prem_m
    enriched["car_insurance_premium_monthly"] = car_prem_m
    enriched["total_insurance_monthly"]  = total_ins_m
    enriched["insurance"] = total_ins_m
    enriched["investment_monthly"] = total_inv_m
    enriched["investment_breakdown"] = inv_breakdown
    enriched["primary_investment"] = primary_investment


    enriched["has_disability"] = bool(user_input.get("has_disability", False))
    enriched["disability_types"] = list(user_input.get("disability_types", []))

   
    enriched["education_qualification"] = str(user_input.get("education_qualification", "")).strip()

    errors = validate_user_input(enriched)
    if errors:
        return {"validation_errors": errors}

    m   = _load_models()
    vec = build_feature_vector(enriched)

    risk_enc  = m["rf_risk"].predict(vec)[0]
    cat_enc = m["rf_cat"].predict(vec)[0]
    risk_prob = m["rf_risk"].predict_proba(vec)[0]

    risk_level = m["le_risk"].inverse_transform([risk_enc])[0]
    financial_category = m["le_cat"].inverse_transform([cat_enc])[0]
    risk_confidence = float(max(risk_prob) * 100)

    dti = round(float(enriched.get("loan_repayment", 0)) / income_monthly * 100, 1) if income_monthly > 0 else 0
    total_exp = sum(float(enriched.get(k, 0)) for k in
                    ["loan_repayment","rent","insurance","groceries","transport","healthcare","education"])
    savings_cap = round(max(0, (income_monthly - total_exp) / income_monthly * 100), 1) if income_monthly > 0 else 0

    recs = get_recommendations(enriched, risk_level, financial_category)

    return {
        "risk_level": risk_level,
        "financial_category": financial_category.replace("_", " "),
        "risk_confidence": round(risk_confidence, 1),
        "has_disability": enriched["has_disability"],
        "disability_types": enriched["disability_types"],
        "metrics": {
            "monthly_income": round(income_monthly),
            "debt_to_income": dti,
            "savings_capacity": savings_cap,
            "monthly_emi": round(float(enriched.get("loan_repayment", 0))),
            "insurance_monthly": round(total_ins_m),
            "investment_monthly": round(total_inv_m),
        },
        "recommendations": recs,
    }