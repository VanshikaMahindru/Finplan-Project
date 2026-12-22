import re
import pandas as pd
import numpy as np
import os

def _format_benefit(amount):
    if amount is None or (isinstance(amount, float) and np.isnan(amount)) or amount <= 0:
        return ""
    if amount >= 10_000_000:
        return f"Rs {amount / 10_000_000:.2f} Cr".rstrip('0').rstrip('.')
    if amount >= 100_000:
        return f"Rs {amount / 100_000:.2f} L".rstrip('0').rstrip('.')
    return f"Rs {int(amount):,}"

def _fix_punctuation(text: str) -> str:
    if not text or not str(text).strip():
        return ""
    t = str(text).strip()
    t = re.sub(
        r'([a-z,]) (The |An |If |For |He |She |They |It |This |That |However |Additionally |Documents |Required |Certificate |Applicant )',
        r'\1. \2', t
    )
    if t and t[-1] not in '.!?':
        t += '.'
    return t

def load_schemes(filepath=None):
    if filepath is None:
        base     = os.path.dirname(os.path.abspath(__file__))
        filepath = os.path.join(base, "data", "schemes_mod.csv")

    df = pd.read_csv(filepath)

    str_cols = [
        "SchemeName", "FriendlyDescription", "SchemeType", "BenefitType",
        "Gender", "Religion", "Category", "Occupation",
        "EducationQualification", "State", "UrbanRural",
        "TargetBeneficiary", "SpecialEligibilityCriteria",
        "RequiredDocuments", "ApplicationMode", "SchemeProvider", "Tags",
        "DisabilityRelevance", "DisabilityType",
    ]
    for c in str_cols:
        if c in df.columns:
            df[c] = df[c].fillna("").astype(str).str.strip()
    for c in ["MaxFinancialBenefit", "MinAge", "MaxAnnualIncome"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["Gender", "Religion", "Category", "Occupation", "State",
              "UrbanRural", "SchemeType", "Tags", "TargetBeneficiary",
              "DisabilityRelevance", "EducationQualification"]:
        if c in df.columns:
            df[c + "_lc"] = df[c].str.lower()
    return df

SCHEMES_DF = load_schemes()

def validate_user_input(user_data: dict) -> list:
    errors = []
    income = float(user_data.get("income_monthly", user_data.get("income", 0)))
    age = int(user_data.get("age", 0))
    retire = int(user_data.get("desired_retirement_age", 60))
    emi = float(user_data.get("loan_repayment", 0))
    rent  = float(user_data.get("rent", 0))
    groceries = float(user_data.get("groceries", 0))
    transport = float(user_data.get("transport", 0))
    healthcare = float(user_data.get("healthcare", 0))
    education = float(user_data.get("education", 0))
    marital = user_data.get("marital_status", "Single")
    num_children = int(user_data.get("num_children", 0))
    has_life = bool(user_data.get("has_life_insurance", False))
    has_health = bool(user_data.get("has_health_insurance", False))
    has_car = bool(user_data.get("has_car_insurance", False))
    life_prem = float(user_data.get("life_insurance_premium", 0))
    health_prem = float(user_data.get("health_insurance_premium", 0))
    car_prem = float(user_data.get("car_insurance_premium", 0))
    total_ins = float(user_data.get("total_insurance_monthly", 0))
    inv_amt = float(user_data.get("investment_monthly", 0))
    dependents = int(user_data.get("dependents", 0))
    if age < 18 or age > 120:
        errors.append("Age must be between 18 and 120.")
    if income <= 0:
        errors.append("Monthly income must be greater than zero.")
    if retire <= age:
        errors.append(f"Retirement age ({retire}) must be greater than current age ({age}).")
    if retire < 40 or retire > 80:
        errors.append("Retirement age must be between 40 and 80.")
    if dependents > 200:
        errors.append("Dependents cannot exceed 200.")
    if num_children > 20:
        errors.append("Number of children cannot exceed 20.")

    total_expenses = emi + rent + total_ins + groceries + transport + healthcare + education
    if income > 0 and total_expenses > income * 2.0:
        errors.append(
            f"Total expenses (Rs {int(total_expenses):,}) exceed 200% of monthly income "
            f"(Rs {int(income):,}). Please re-check your figures."
        )
    if rent  > income > 0: errors.append("Monthly rent cannot exceed monthly income.")
    if emi   > income > 0: errors.append("Loan EMI cannot exceed monthly income.")
    if has_life   and life_prem  == 0: errors.append("Life Insurance enabled — please enter your monthly premium.")
    if has_health and health_prem == 0: errors.append("Health Insurance enabled — please enter your monthly premium.")
    if has_car    and car_prem   == 0: errors.append("Vehicle Insurance enabled — please enter your monthly premium.")
    if num_children > 0 and marital == "Single":
        errors.append("Children count > 0 is not valid when marital status is 'Single'.")
    if inv_amt > income > 0:
        errors.append("Total monthly investment cannot exceed monthly income.")
    for field, label in [("groceries","Groceries"),("transport","Transport"),
                         ("healthcare","Healthcare"),("education","Education")]:
        if float(user_data.get(field, 0)) < 0:
            errors.append(f"{label} cannot be negative.")
    return errors


def normalize_to_monthly(amount, frequency):
    freq = str(frequency).lower()
    if freq in ("yearly","annual","annually"): 
        return amount / 12
    elif freq == "quarterly":                  
        return amount / 3
    elif freq in ("half-yearly","semi-annual"): 
        return amount / 6
    elif freq == "weekly":                     
        return amount * 52 / 12
    return amount

def _gender_matches(row_gender_lc: str, user_gender: str) -> int:
    rg = row_gender_lc.strip()
    ug = user_gender.lower().strip()
    if rg in ("all", ""):                           
        return 0
    if ug in ("", "all"):                           
        return 0
    if rg == "female" and ug == "female":      
        return 2
    if rg == "male" and ug == "male":        
        return 2
    if rg == "transgender" and ug == "transgender": 
        return 2
    return -99

def _age_matches(min_age, user_age: int) -> int:
    if min_age is None or (isinstance(min_age, float) and np.isnan(min_age)):
        return 0
    min_age_int = int(min_age)
    if min_age_int <= 0:
        return 0
    return 1 if user_age >= min_age_int else -99

def _religion_matches(row_religion_lc: str, user_religion: str) -> int:
    rr = row_religion_lc.strip()
    ur = user_religion.lower().strip()
    if rr in ("all", "any", ""):   return 0
    if ur in ("all", "any", ""):   return 0
    row_rels = {r.strip() for r in rr.split()}
    if ur in row_rels:             return 2
    if "minority" in row_rels:
        return -99 if ur == "hindu" else 1
    if "brahmin" in row_rels:
        return 0 if ur == "hindu" else -99
    return -99

def _caste_matches(row_category_lc: str, user_caste: str) -> int:
    cat = row_category_lc.strip()
    uc  = user_caste.lower().strip()
    if cat in ("all", ""):  return 0
    caste_specific = {"sc", "st", "obc", "ews", "bpl", "minority", "brahmin", "bc"}
    if uc == "general":
        return -99 if any(s in cat for s in caste_specific) else 0
    row_cats = {c.strip() for c in re.split(r'[,\s]+', cat) if c.strip()}
    if uc in row_cats:              return 2
    if row_cats <= {"all", ""}:     return 0
    return -1

def _state_matches(row_state_lc: str, user_state: str) -> int:
    rs = row_state_lc.strip()
    us = user_state.lower().strip()
    if rs in ("all india", "all states", "not specified", ""):
        return 0
    if not us or us in ("other", "all india", "all states"):
        return 0
    if us == rs or us in rs or rs in us:
        return 2
    return -99

def _income_matches(max_annual_income, user_income_monthly: float) -> int:
    if max_annual_income is None or (isinstance(max_annual_income, float) and np.isnan(max_annual_income)):
        return 0
    if max_annual_income <= 0:
        return 0
    user_annual = user_income_monthly * 12
    return 1 if user_annual <= max_annual_income else -1

_EDU_RANK = {
    "no formal education": 0,
    "10th": 1,
    "12th": 2,
    "diploma": 3,
    "graduate": 4,
    "postgraduate": 5,
    "phd": 6,
}

def _education_matches(row_edu_lc: str, user_edu: str) -> int:
    re_str = row_edu_lc.strip() if row_edu_lc else ""
    ue_str = user_edu.strip().lower() if user_edu else ""
    if not re_str or re_str in ("all", ""):
        return 0
    if not ue_str:
        return 0   
    
    scheme_levels = [rank for key, rank in _EDU_RANK.items() if key in re_str]
    if not scheme_levels:
        return 0   
    min_required = min(scheme_levels)
    user_rank    = _EDU_RANK.get(ue_str, -1)
    if user_rank == -1:
        return 0   
    if user_rank >= min_required:
        return 1   
    return -99    

_EXCLUSIVE_OCC_KEYWORDS = {
    "fisherman", "fisher", "fishing",
    "farmer", "agricultur", "kisan", "horticultur",
    "student",
    "labour", "construction worker", "shramik",
    "artisan", "weaver", "handloom",
    "migrant worker", "domestic worker", "street vendor",
    "beedi worker", "mine worker", "sanitation worker", "safai karmachari",
}

_OCC_ALIASES = {
    "salaried": ["salaried", "employee"],
    "self employed": ["self employed", "professional", "consultant"],
    "business": ["msme owner", "business", "shopkeeper"],
    "freelancer": ["freelancer", "self employed"],
    "farmer": ["farmer", "agricultur", "kisan", "horticultur"],
    "fisherman": ["fisherman", "fisher", "fishing"],
    "labour": ["labour", "construction worker", "shramik","migrant worker", "unorganized worker", "domestic worker"],
    "artisan": ["artisan", "weaver", "handloom", "craft"],
    "student": ["student"],
    "entrepreneur": ["entrepreneur", "msme owner", "startup"],
}

def _occupation_matches(row_occ_lc: str, user_occ: str) -> int:
    ro = row_occ_lc.strip()
    uo = user_occ.lower().strip().replace("_", " ")
    if ro in ("all", ""):
        return 0
    aliases = _OCC_ALIASES.get(uo, [uo])
    if any(a in ro for a in aliases):
        return 1
    for excl in _EXCLUSIVE_OCC_KEYWORDS:
        if excl in ro:
            return -99
    return -1 

def _urban_rural_matches(row_ur_lc: str, user_area: str) -> int:
    rv = row_ur_lc.strip()
    uv = user_area.lower().strip()
    if rv in ("both", ""):  return 0
    if not uv:              return 0
    return 1 if rv == uv else -1

def _disability_matches(
    disability_relevance: str,
    disability_type: str,
    user_has_disability: bool,
    user_disability_types: list
) -> int:
    dr = disability_relevance.strip()
    dt = disability_type.strip()
    if dr == "Exclusively for PwD":
        if not user_has_disability:
            return -99
        score = 4
    elif dr == "Includes PwD":
        if not user_has_disability:
            return 0
        score = 2
    else:
        return 0
    if dt and user_disability_types:
        dt_lower = dt.lower()
        for udt in user_disability_types:
            if udt.lower() in dt_lower or any(p.strip() in dt_lower for p in udt.lower().split("/")):
                score += 1
                break
    return score

def search_schemes(
    keywords:  list,
    max_results: int   = 4,
    user_age: int   = 30,
    user_gender: str   = "",
    user_caste:  str   = "general",
    user_religion:str   = "all",
    user_state: str   = "",
    user_income_monthly: float = 0,
    user_occupation: str   = "salaried",
    user_area: str   = "",
    user_education: str   = "",
    scheme_type_filter: str   = "",
    user_has_disability: bool  = False,
    user_disability_types: list  = None,
) -> list:
    if user_disability_types is None:
        user_disability_types = []

    kw_lower = [k.lower() for k in keywords if k]
    results  = []

    for _, row in SCHEMES_DF.iterrows():
        searchable = (
            row.get("Tags_lc", "") + " " +
            row.get("SchemeType_lc", "") + " " +
            row.get("TargetBeneficiary_lc", "") + " " +
            row.get("SchemeName", "").lower() + " " +
            row.get("FriendlyDescription",  "").lower() + " " +
            row.get("Occupation_lc", "").lower()
        )
        kw_score = sum(1 for kw in kw_lower if kw in searchable)
        if kw_score == 0:
            continue

        if scheme_type_filter:
            if scheme_type_filter.lower() not in row.get("SchemeType_lc", ""):
                continue

        g_score = _gender_matches(row.get("Gender_lc",   ""), user_gender)
        ag_score  = _age_matches(row.get("MinAge"), user_age)
        rel_score = _religion_matches(row.get("Religion_lc",""), user_religion)
        ca_score = _caste_matches(row.get("Category_lc",  ""), user_caste)
        st_score = _state_matches(row.get("State_lc",     ""), user_state)
        dis_score = _disability_matches(
            row.get("DisabilityRelevance", ""),
            row.get("DisabilityType", ""),
            user_has_disability,
            user_disability_types,
        )
        occ_score = _occupation_matches(row.get("Occupation_lc", ""), user_occupation)
        edu_score = _education_matches(row.get("EducationQualification_lc", ""), user_education)

        if any(s == -99 for s in (g_score, ag_score, rel_score, ca_score, st_score,dis_score, occ_score, edu_score)):
            continue

        inc_score  = _income_matches(row.get("MaxAnnualIncome"), user_income_monthly)
        ur_score = _urban_rural_matches(row.get("UrbanRural_lc", ""), user_area)
        app_mode = row.get("ApplicationMode", "").lower()
        online_b = 1 if "online" in app_mode else 0
        national_b = 1 if (
            not user_state and
            row.get("State_lc", "").strip() in ("all india", "all states", "")
        ) else 0
        max_ben = row.get("MaxFinancialBenefit")
        if isinstance(max_ben, float) and np.isnan(max_ben):
            max_ben = None
        ben_b = (2 if (max_ben and max_ben >= 100_000) else
                 1 if (max_ben and max_ben > 0) else 0)
        edu_bonus = 1 if edu_score == 1 else 0
        total = (
            kw_score + g_score + ag_score + rel_score + ca_score + st_score +
            inc_score + occ_score + ur_score + dis_score +
            edu_bonus + online_b + national_b + ben_b
        )
        if total <= 0:
            continue

        elig_parts = []
        cat_val = row.get("Category", "")
        if cat_val.lower() not in ("all", ""):
            elig_parts.append(f"Category: {cat_val}")
        min_age_val = row.get("MinAge")
        if min_age_val is not None and not (isinstance(min_age_val, float) and np.isnan(min_age_val)) and min_age_val > 0:
            elig_parts.append(f"Min Age: {int(min_age_val)} years")
        max_inc = row.get("MaxAnnualIncome")
        if max_inc is not None and not (isinstance(max_inc, float) and np.isnan(max_inc)) and max_inc > 0:
            elig_parts.append(f"Max Annual Income: {_format_benefit(max_inc)}")
        ur_val = row.get("UrbanRural", "")
        if ur_val.lower() not in ("both", ""):
            elig_parts.append(f"Area: {ur_val}")
        edu_val = row.get("EducationQualification", "")
        if edu_val:
            elig_parts.append(f"Education Required: {edu_val}")
        occ_val = row.get("Occupation", "")
        if occ_val and occ_val.lower() not in ("all", ""):
            elig_parts.append(f"Occupation: {occ_val}")
        tb = row.get("TargetBeneficiary", "")
        if tb and len(tb) > 5:
            elig_parts.append(tb[:200])
        dr = row.get("DisabilityRelevance", "")
        dt = row.get("DisabilityType", "")
        if dr == "Exclusively for PwD":
            dis_note = "Exclusively for Persons with Disability"
            if dt: dis_note += f" ({dt})"
            elig_parts.append(dis_note)
        elif dr == "Includes PwD":
            elig_parts.append("Open to Persons with Disability")

        elig_str = _fix_punctuation("; ".join(elig_parts)) if elig_parts else "Check official website."
        docs        = row.get("RequiredDocuments", "")
        description = row.get("FriendlyDescription", "").strip() or row.get("SchemeName", "")

        results.append({
            "score": total,
            "name": row.get("SchemeName", ""),
            "description": description[:250],
            "category": row.get("SchemeType", ""),
            "benefit_type": row.get("BenefitType",    ""),
            "financial_amount":  _format_benefit(max_ben),
            "financial_amount_raw": float(max_ben) if max_ben else 0,
            "max_annual_income": float(max_inc) if (max_inc and not np.isnan(float(max_inc))) else None,
            "eligibility": elig_str,
            "application": row.get("ApplicationMode",""),
            "online": "online" in app_mode,
            "provider": (row.get("SchemeProvider","Government of India") or "Government of India")[:80],
            "state": row.get("State", ""),
            "is_national": row.get("State_lc","").strip() in ("all india","all states",""),
            "documents": docs[:300] + ("..." if len(docs) > 300 else ""),
            "special_criteria": _fix_punctuation(row.get("SpecialEligibilityCriteria","")[:300]),
            "disability_relevance": dr,
            "disability_type": dt,
        })

    results.sort(key=lambda x: (x["score"], x.get("financial_amount_raw", 0)), reverse=True)
    for r in results:
        r.pop("financial_amount_raw", None)
    return results[:max_results]

def compute_priority_weights(user_data: dict) -> dict:
    income = float(user_data.get("income_monthly", 0))
    dependents = int(user_data.get("dependents", 0))
    num_children = int(user_data.get("num_children", 0))
    marital = user_data.get("marital_status", "Single")
    housing = user_data.get("housing_status", "Rent")
    age = int(user_data.get("age", 30))
    retirement_age = int(user_data.get("desired_retirement_age", 60))
    has_life_ins = bool(user_data.get("has_life_insurance", False))
    has_health_ins = bool(user_data.get("has_health_insurance", False))
    total_inv = float(user_data.get("investment_monthly", 0))
    emi = float(user_data.get("loan_repayment", 0))
    has_disability = bool(user_data.get("has_disability", False))
    years_to_retire = max(1, retirement_age - age)
    dti = emi / income if income > 0 else 0

    weights = {
        "emergency_fund": 0.20, "insurance": 0.15, "retirement": 0.15,
        "housing": 0.10, "investments": 0.15, "child_education": 0.00,
        "child_marriage": 0.00, "discretionary": 0.10, "debt_repayment": 0.15,
    }

    total_dep  = dependents + num_children
    dep_factor = min(total_dep * 0.05, 0.25)
    weights["insurance"] += dep_factor
    weights["emergency_fund"] += dep_factor * 0.8
    weights["discretionary"]  -= dep_factor

    if num_children > 0 and marital == "Married":
        cw = min(num_children * 0.06, 0.20)
        weights["child_education"] += cw
        if user_data.get("child_plan_marriage"):
            weights["child_marriage"] += cw * 0.5
        weights["investments"]   -= cw * 0.5
        weights["discretionary"] -= cw * 0.3

    if housing == "Rent":
        weights["housing"] += 0.08
        weights["discretionary"] -= 0.04

    if years_to_retire <= 10:
        weights["retirement"] += 0.12; weights["investments"] -= 0.06
    elif years_to_retire <= 20:
        weights["retirement"] += 0.06

    if has_life_ins and has_health_ins:
        weights["insurance"] -= 0.06
    if total_inv > 0:
        weights["investments"] = max(weights["investments"] - 0.03, 0.05)
    if dti > 0.4:
        weights["debt_repayment"] += 0.10
        weights["discretionary"] -= 0.05
        weights["investments"] -= 0.05
    if has_disability:
        weights["insurance"] = weights.get("insurance", 0.15) + 0.05
        weights["discretionary"] = max(weights.get("discretionary", 0.10) - 0.05, 0.02)

    total = sum(weights.values())
    if total > 0:
        weights = {k: round(max(v, 0) / total, 3) for k, v in weights.items()}
    return weights


def build_monthly_breakdown(user_data: dict) -> dict:
    income = float(user_data.get("income_monthly", user_data.get("income", 0)))
    rent = float(user_data.get("rent", 0))
    emi = float(user_data.get("loan_repayment", 0))
    ins_monthly = float(user_data.get("total_insurance_monthly", 0))
    groceries = float(user_data.get("groceries", 0))
    transport = float(user_data.get("transport", 0))
    healthcare = float(user_data.get("healthcare", 0))
    education = float(user_data.get("education", 0))
    inv_monthly = float(user_data.get("investment_monthly", 0))
    life_prem = float(user_data.get("life_insurance_premium_monthly",   0))
    health_prem = float(user_data.get("health_insurance_premium_monthly", 0))
    car_prem = float(user_data.get("car_insurance_premium_monthly",    0))
    inv_breakdown = user_data.get("investment_breakdown", {})

    total_fixed = rent + emi + ins_monthly + groceries + transport + healthcare + education + inv_monthly
    remaining = income - total_fixed

    return {
        "monthly_income": round(income),
        "rent": round(rent),
        "loan_emi": round(emi),
        "insurance_monthly": round(ins_monthly),
        "insurance_breakdown": {
            "Life / Term Plan": round(life_prem),
            "Health / Mediclaim": round(health_prem),
            "Vehicle Insurance": round(car_prem),
        },
        "groceries": round(groceries),
        "transport": round(transport),
        "healthcare": round(healthcare),
        "education": round(education),
        "current_investment":  round(inv_monthly),
        "investment_breakdown": {k: round(v) for k, v in inv_breakdown.items() if v > 0},
        "total_expenses": round(total_fixed),
        "remaining_savings": round(remaining),
        "is_deficit": remaining < 0,
        "deficit_amount": round(abs(min(remaining, 0))),
    }


def build_savings_plan(user_data: dict, priority_weights: dict) -> dict:
    income = float(user_data.get("income_monthly", user_data.get("income", 0)))
    breakdown= build_monthly_breakdown(user_data)
    saveable = max(0, breakdown["remaining_savings"])
    age = int(user_data.get("age", 30))
    ret_age  = int(user_data.get("desired_retirement_age", 60))
    yrs = max(1, ret_age - age)
    emi = float(user_data.get("loan_repayment", 0))
    dti = emi / income if income > 0 else 0
    risk = user_data.get("risk_level", "Low")
    housing = user_data.get("housing_status", "Rent")
    num_ch = int(user_data.get("num_children", 0))

    if risk == "High" or dti > 0.4:
        rule = "60/20/20 (Debt-Priority)"; needs_pct, wants_pct, save_pct = 0.60, 0.20, 0.20
    elif risk == "Medium":
        rule = "50/25/25 (Balanced)";  needs_pct, wants_pct, save_pct = 0.50, 0.25, 0.25
    else:
        rule = "50/20/30 (Wealth-Building)"; needs_pct, wants_pct, save_pct = 0.50, 0.20, 0.30

    target_savings = income * save_pct
    actual_savings = min(saveable, target_savings)

    relevant_goals = {
        "Emergency Fund (3-6 months)":   priority_weights.get("emergency_fund", 0.20),
        "Insurance Allocation": priority_weights.get("insurance", 0.12),
        "Retirement Fund (NPS/EPF/PPF)": priority_weights.get("retirement", 0.18),
        "Housing Fund": priority_weights.get("housing", 0.10) if housing == "Rent" else 0,
        "Mutual Funds / SIP": priority_weights.get("investments", 0.15),
        "Child Education Fund": priority_weights.get("child_education", 0) if num_ch > 0 else 0,
        "Child Marriage Fund": priority_weights.get("child_marriage",  0) if num_ch > 0 else 0,
        "Extra Debt Repayment":  priority_weights.get("debt_repayment",  0.10) if dti > 0.2 else 0,
        "Discretionary Savings":  priority_weights.get("discretionary",   0.10),
    }
    active  = {k: v for k, v in relevant_goals.items() if v > 0}
    total_w = sum(active.values())
    allocation = {}
    if total_w > 0 and actual_savings > 0:
        allocation = {k: round(actual_savings * v / total_w) for k, v in active.items()}

    if yrs <= 15:
        ret_style = "Conservative (NPS Debt + SCSS + FDs + Bonds)"
    elif yrs <= 25:
        ret_style = "Balanced (NPS Equity 50% + Debt 50% + Index Funds)"
    else:
        ret_style = "Aggressive Growth (ELSS + Index Funds + NPS Equity 75%)"

    return {
        "rule": rule,
        "needs_budget": round(income * needs_pct),
        "wants_budget": round(income * wants_pct),
        "target_savings": round(target_savings),
        "actual_savings": round(actual_savings),
        "allocation": allocation,
        "retirement_style": ret_style,
        "years_to_retire":  yrs,
    }


def build_deficit_strategies(user_data: dict, breakdown: dict) -> list:
    income = float(user_data.get("income_monthly", user_data.get("income", 0)))
    deficit = breakdown["deficit_amount"]
    occupation  = str(user_data.get("occupation", "Salaried")).lower().replace("_", " ")
    emi = float(user_data.get("loan_repayment", 0))
    rent = float(user_data.get("rent", 0))
    groceries = float(user_data.get("groceries", 0))
    transport = float(user_data.get("transport", 0))
    healthcare = float(user_data.get("healthcare", 0))
    education = float(user_data.get("education", 0))
    insurance = float(user_data.get("total_insurance_monthly", 0))
    investments = float(user_data.get("investment_monthly", 0))

    strategies = []
    gap_pct = round(deficit / income * 100, 1) if income > 0 else 0

    expense_items = [
        ("Investments",  investments),
        ("Rent",  rent),
        ("Loan EMI",  emi),
        ("Groceries", groceries),
        ("Transport", transport),
        ("Education",education),
        ("Healthcare", healthcare),
        ("Insurance", insurance),
    ]
    top_expenses = sorted([(k, v) for k, v in expense_items if v > 0], key=lambda x: x[1], reverse=True)[:3]

    for name, val in top_expenses:
        pct = round(val / income * 100, 1) if income > 0 else 0
        if name == "Investments":
            strategies.append(
                f"PAUSE all investments (Rs {int(val):,}/mo) immediately. You cannot invest money you "
                f"don't have — eliminating the deficit must come first. Resume once cash-flow positive for 2 months."
            )
        elif name == "Rent" and val > income * 0.35:
            strategies.append(
                f"Rent (Rs {int(val):,}/mo = {pct}% of income) exceeds the safe 30-35% threshold. "
                f"Consider adding a flatmate, negotiating a reduction, or relocating to a lower-cost area."
            )
        elif name == "Loan EMI":
            strategies.append(
                f"Loan EMI (Rs {int(val):,}/mo) is a major burden. Contact your bank for a 3-6 month "
                f"moratorium, tenure extension, or debt consolidation to reduce monthly outflow."
            )
        elif name == "Groceries":
            strategies.append(
                f"Grocery spend (Rs {int(val):,}/mo) can be cut 20-30% via weekly meal planning, "
                f"wholesale buying, ration card usage at fair-price shops, and reducing restaurant orders."
            )
        elif name == "Transport":
            strategies.append(
                f"Transport (Rs {int(val):,}/mo) — switch to monthly metro/bus passes (30-50% cheaper), "
                f"try carpooling, or negotiate work-from-home days to cut commuting costs."
            )
        elif name == "Education":
            strategies.append(
                f"Education spend (Rs {int(val):,}/mo) — apply for government pre-matric/post-matric "
                f"scholarships and state-level fee-waiver schemes."
            )

    if any(k in occupation for k in ("salaried", "employee")):
        strategies.append(
            "Ask your employer for advance salary, unused leave encashment, or an off-cycle increment. "
            "Also explore side income: tutoring, freelancing your skill on weekends, or gig work."
        )
    elif any(k in occupation for k in ("self employed", "freelancer")):
        strategies.append(
            "Immediately collect all overdue client payments. Raise rates for new clients 10-15% "
            "and focus on your highest-margin services."
        )
    elif "business" in occupation or "entrepreneur" in occupation:
        strategies.append(
            "Explore MUDRA Shishu/Kishore loan (Rs 50K-5L) to bridge cash flow. "
            "Review and cut all non-essential business expenses immediately."
        )
    elif any(k in occupation for k in ("farmer", "fisherman")):
        strategies.append(
            "Apply for PM-Kisan Samman Nidhi (Rs 6,000/year), PM-KISAN Mandhan pension, "
            "and KCC (Kisan Credit Card) for short-term agriculture credit at low interest."
        )
    elif "labour" in occupation or "artisan" in occupation:
        strategies.append(
            "Register with your state's BOCW (Building & Other Construction Workers) welfare board "
            "or the e-Shram portal to access cash assistance, insurance, and pension benefits."
        )
    elif "student" in occupation:
        strategies.append(
            "Apply for NSP (National Scholarship Portal) scholarships and your institution's "
            "fee-waiver program. A part-time job, tutoring, or campus stipend can close the gap."
        )
    else:
        strategies.append(
            "Enrol in PM Kaushal Vikas Yojana (PMKVY) — free certified skill training that "
            "can unlock better-paying work within 3-6 months (pmkvyofficial.org)."
        )

    strategies.append(
        "For an immediate bridge: a personal loan from a bank/NBFC (10-18% p.a.) is far cheaper "
        "than credit card debt (36-42% p.a.). Compare rates on BankBazaar or Paisabazaar."
    )
    strategies.append(
        "Reduce mandatory expenses via government entitlements: PM-JAY (Rs 5L/year hospital cover), "
        "NFSA ration card (subsidised food grain), LPG PAHAL subsidy."
    )
    if emi > 0:
        strategies.append(
            "Debt Snowball: list loans smallest-to-largest balance; pay minimums on all but the smallest, "
            "throw every spare rupee at it. Once cleared, redirect that EMI to the next loan."
        )
    strategies.append(
        "Last resort — liquid asset review: idle FDs, low-return savings, or gold holdings that earn "
        "less than your debt interest rate. Partial liquidation to clear high-interest debt saves more."
    )
    strategies.insert(0,
        f"DEFICIT: Expenses exceed income by Rs {int(deficit):,}/month ({gap_pct}% over budget). "
        f"No savings are possible until this gap is closed. Strategies below are ranked by fastest impact."
    )
    return strategies


def get_recommendations(user_data: dict, risk_level: str, financial_category: str) -> dict:
    schemes, advice, alerts = [], [], []

    income  = float(user_data.get("income_monthly", user_data.get("income", 0)))
    dependents  = int(user_data.get("dependents", 0))
    num_children = int(user_data.get("num_children", 0))
    marital = user_data.get("marital_status", "Single")
    housing = user_data.get("housing_status", "Rent")
    gender  = str(user_data.get("gender", "")).strip().lower()
    age = int(user_data.get("age", 30))
    ret_age = int(user_data.get("desired_retirement_age", 60))
    yrs_to_ret = max(1, ret_age - age)
    occupation = str(user_data.get("occupation", "Salaried")).lower().replace("_", " ")
    education = str(user_data.get("education_qualification", "")).strip()
    state = str(user_data.get("state", "")).strip()
    community = str(user_data.get("community", "general")).strip().lower()
    religion = str(user_data.get("religion", "all")).strip().lower()
    area = str(user_data.get("city_tier", "")).strip().lower()
    user_area = "rural" if area == "tier_3" else ("urban" if area == "tier_1" else "")
    emi = float(user_data.get("loan_repayment", 0))
    has_life = bool(user_data.get("has_life_insurance", False))
    has_health = bool(user_data.get("has_health_insurance", False))
    has_retire = int(user_data.get("has_retirement_plan", 0))
    has_business = int(user_data.get("has_business_plan", 0))
    investments_list = user_data.get("investments_list", [])
    inv_monthly  = float(user_data.get("investment_monthly", 0))
    has_children = (num_children > 0 and marital == "Married")
    child_edu = has_children and bool(user_data.get("child_plan_education", False))
    child_mar = has_children and bool(user_data.get("child_plan_marriage",  False))
    child_abr = has_children and bool(user_data.get("child_plan_abroad",    False))
    total_dep = dependents + num_children
    dti = emi / income if income > 0 else 0
    has_disability   = bool(user_data.get("has_disability", False))
    disability_types = list(user_data.get("disability_types", []))

    user_data["risk_level"] = risk_level
    priority_weights = compute_priority_weights(user_data)

    def find(keywords, n=2, stype=""):
        return search_schemes(
            keywords,
            max_results=n,
            user_age=age,
            user_gender=gender,
            user_caste=community,
            user_religion=religion,
            user_state=state,
            user_income_monthly=income,
            user_occupation=occupation,
            user_area=user_area,
            user_education=education,
            scheme_type_filter=stype,
            user_has_disability=has_disability,
            user_disability_types=disability_types,
        )

    monthly_breakdown  = build_monthly_breakdown(user_data)
    is_deficit = monthly_breakdown["is_deficit"]
    deficit_strategies = []

    if is_deficit:
        deficit_amount = monthly_breakdown["deficit_amount"]
        alerts.insert(0,
            f"CRITICAL: Monthly expenses exceed income by Rs {int(deficit_amount):,}. "
            f"No savings are possible until this gap is closed. See the Deficit Action Plan below."
        )
        deficit_strategies = build_deficit_strategies(user_data, monthly_breakdown)
        schemes += find(["welfare", "pmjay", "health", "subsidy", "ration", "bpl", "relief"], n=3,
                        stype="welfare assistance")
        schemes += find(["loan", "credit", "mudra", "financial assistance"], n=2)

    if risk_level == "High":
        alerts.append("CRITICAL: Financial risk is HIGH. Prioritise debt reduction immediately.")
        advice.append("Reduce or consolidate high-interest EMIs before making any new investments.")
    elif risk_level == "Medium":
        advice.append("Finances are moderately stable. Build an emergency fund (3-6 months expenses) first.")
    else:
        if not is_deficit:
            advice.append("Good financial position. Focus on wealth building and long-term optimisation.")

    if total_dep >= 3:
        alerts.append(f"You have {total_dep} dependents — life & health insurance are CRITICAL.")

    if has_disability:
        dis_type_str = ", ".join(disability_types) if disability_types else "General"
        alerts.append(
            f"Disability ({dis_type_str}): You may be eligible for Divyangjan-specific schemes. "
            f"A UDID card (uniqueiddisability.gov.in) unlocks exclusive benefits."
        )
        advice.append("Ensure you have a UDID card — mandatory for most PwD scheme benefits.")
        if not has_health:
            alerts.append("No health insurance: PM-JAY gives Rs 5L/year cover with priority for PwD.")
        schemes += find(["divyangjan", "disability", "differently abled", "handicap", "pwd"], n=3)
        schemes += find(["scholarship", "disabled", "assistive", "rehabilitation"], n=2)
        if any("visual" in t.lower() for t in disability_types):
            schemes += find(["blind", "visually impaired", "visual disability"], n=2)
        if any("hearing" in t.lower() or "speech" in t.lower() for t in disability_types):
            schemes += find(["deaf", "hearing impaired", "speech disability"], n=2)
        if any("locomotor" in t.lower() or "physical" in t.lower() for t in disability_types):
            schemes += find(["locomotor", "orthopedic", "physical disability", "mobility"], n=2)
        if any("intellectual" in t.lower() for t in disability_types):
            schemes += find(["intellectual disability", "autism"], n=2)

    if not has_life and total_dep > 0:
        alerts.append("No life insurance. With dependents, a term plan (10-15x annual income) is essential.")
        schemes += find(["life insurance", "term insurance", "lic", "insurance"])
    if not has_health:
        advice.append("Health insurance is urgent — one hospitalisation can wipe out years of savings.")
        schemes += find(["health", "medical", "insurance", "ayushman"])

    if not has_retire:
        alerts.append("No retirement plan. Open an NPS account — tax deduction under Section 80CCD.")
        schemes += find(["pension", "nps", "retirement", "provident fund"], stype="pension")
    if yrs_to_ret <= 15:
        advice.append(f"Only {yrs_to_ret} years to retirement — shift to conservative: NPS debt, SCSS, FDs.")
        schemes += find(["senior citizen", "scss", "pension", "old age"], n=2, stype="pension")
    elif yrs_to_ret <= 25:
        advice.append(f"{yrs_to_ret} years to retirement: balanced — NPS equity + NPS debt + index funds.")
    else:
        advice.append(f"{yrs_to_ret} years to retirement: maximise equity — ELSS, index funds, NPS equity.")
        if not is_deficit:
            schemes += find(["mutual fund", "elss", "sip", "investment"], n=2)

    if has_children:
        advice.append(f"With {num_children} child(ren): Sukanya Samriddhi Yojana + child SIP are top priorities.")
        schemes += find(["scholarship", "children", "child", "education"], stype="scholarship")
        if child_edu:
            advice.append("Higher education goal: explore Vidya Lakshmi loan and NPS Vatsalya.")
            schemes += find(["scholarship", "education", "higher education"], stype="scholarship")
        if child_mar:
            advice.append("Marriage fund: SSY matures tax-free; combine with PPF for a long corpus.")
            schemes += find(["marriage", "women", "daughter"], n=2)
        if child_abr:
            advice.append("Study-abroad corpus: USD FDs + international mutual funds via LRS.")

    if housing == "Rent":
        advice.append("PMAY home loan interest subsidy can significantly reduce your future EMI.")
        schemes += find(["housing", "home", "shelter", "awas", "pmay"])

    has_investments = bool(investments_list) and inv_monthly > 0
    if not has_investments and not is_deficit:
        if income < 20000:
            advice.append("Start with PPF (Rs 500/year min) or Post Office RD — safe, guaranteed, tax-efficient.")
            schemes += find(["ppf", "savings", "post office", "deposit"])
        elif income < 50000:
            advice.append("Start a SIP in index funds at Rs 500-Rs 2,000/month — automate it.")
            schemes += find(["mutual fund", "sip", "elss", "investment"])
        else:
            advice.append("Diversify: ELSS (80C) + NPS (80CCD) + index funds for long-term wealth.")
            schemes += find(["elss", "nps", "mutual fund", "ppf"], n=2)
    elif has_investments:
        inv_str = ", ".join(investments_list).replace("_", " ")
        advice.append(f"You invest Rs {int(inv_monthly):,}/month in {inv_str}. Review vs your {risk_level} risk profile.")
        if "Stocks" in investments_list and risk_level == "High":
            advice.append("High debt + direct stocks is risky — shift part to debt instruments.")
        if age > 40 and not any(x in investments_list for x in ("PPF", "NPS")):
            advice.append("At 40+, add PPF or NPS for a tax-efficient long-term debt component.")

    if has_business:
        advice.append("MUDRA Loan (up to Rs 10L), PMEGP subsidy (15-35%), Udyam registration for MSME.")
        schemes += find(["mudra", "msme", "business", "entrepreneur", "loan"], n=2, stype="subsidy")

    if financial_category in ("Tight_Budget", "Debt_Stressed"):
        advice.append("You may qualify for PM-JAY, PDS ration card, and LPG subsidy — apply today.")
        schemes += find(["welfare", "pmjay", "subsidy", "ration", "bpl"], n=2, stype="welfare assistance")

    if any(k in occupation for k in ("farmer", "agricultur", "kisan")):
        advice.append("Check PM-Kisan Samman Nidhi (Rs 6,000/year), PMFBY crop insurance, and KCC loan.")
        schemes += find(["farmer", "agriculture", "kisan", "crop", "pmfby"], n=3)
    elif any(k in occupation for k in ("fisherman", "fisher")):
        advice.append("As a fisherman, PMMSY scheme provides assistance for fishery infrastructure and insurance.")
        schemes += find(["fisherman", "fisheries", "pmmsv", "pmmsy", "aquaculture"], n=3)
    elif any(k in occupation for k in ("labour", "worker", "construction")):
        advice.append("BOCW welfare board, ESI coverage, PMKMY pension, and e-Shram portal benefits apply.")
        schemes += find(["labour", "worker", "construction", "shramik", "esi", "bocw"], n=3)
    elif any(k in occupation for k in ("artisan", "weaver")):
        advice.append("PM Vishwakarma scheme, SFURTI cluster scheme, and handicraft board support apply to artisans.")
        schemes += find(["artisan", "weaver", "handloom", "craft", "vishwakarma", "sfurti"], n=3)
    elif "student" in occupation:
        advice.append("Check National Scholarship Portal (NSP) for pre-matric, post-matric, and merit scholarships.")
        schemes += find(["student", "scholarship", "education", "nsp", "merit"], n=3, stype="scholarship")
    elif "entrepreneur" in occupation:
        advice.append("Startup India, PMEGP subsidy, MUDRA loan, and Udyam registration support your business.")
        schemes += find(["entrepreneur", "startup", "msme", "pmegp", "mudra"], n=3)
    elif "salaried" in occupation:
        schemes += find(["employee", "salaried", "epf", "provident fund", "gratuity"], n=2)
    elif any(k in occupation for k in ("self employed", "freelancer")):
        schemes += find(["self employed", "professional", "nps", "artisan"], n=2)
    elif "business" in occupation:
        schemes += find(["msme", "business", "startup", "udyam"], n=2)

    if education in ("graduate", "postgraduate", "phd"):
        schemes += find(["postgraduate", "research", "fellowship", "higher education"], n=2,
                        stype="scholarship")
    elif education in ("12th", "diploma"):
        schemes += find(["post-matric scholarship", "diploma", "technical education"], n=2,
                        stype="scholarship")
    elif education in ("10th",):
        schemes += find(["pre-matric", "school scholarship", "10th pass"], n=2, stype="scholarship")
    elif education == "no formal education":
        advice.append("PM-PVTG development mission and adult literacy schemes may support skill development.")
        schemes += find(["literacy", "skill development", "pmkvy", "informal worker"], n=2)

    if gender == "female":
        advice.append("Mahila Samman Savings Certificate (7.5% p.a.) and PM Mudra Loan for women entrepreneurs.")
        schemes += find(["women", "mahila", "girl", "female", "empowerment"], n=2)
    elif gender == "transgender":
        schemes += find(["transgender", "welfare", "empowerment"], n=2)

    if age < 30:
        advice.append("Compounding advantage: Rs 2,000/month in ELSS SIP at 25 grows to Rs 60L+ at retirement.")
        schemes += find(["youth", "young", "scholarship"], n=2)
    elif age >= 55:
        advice.append("Near retirement: SCSS (8.2% guaranteed), PMVVY pension, Senior Citizen FDs.")
        schemes += find(["senior citizen", "scss", "pmvvy", "pension", "old age"], n=2, stype="pension")

    caste_advice = {
        "sc":       ("As SC: central/state SC subsidies and reservation benefits apply.",
                     ["sc", "scheduled caste", "dalit", "backward class"]),
        "st":       ("As ST: tribal welfare, Van Dhan Vikas Kendra, Eklavya schools apply.",
                     ["st", "scheduled tribe", "tribal", "adivasi"]),
        "obc":      ("As OBC: NBCFDC scholarships and state OBC schemes available.",
                     ["obc", "backward class", "other backward"]),
        "ews":      ("As EWS: 10% reservation in central schemes; PM-KISAN and PM-AWAS priority.",
                     ["ews", "economically weaker", "bpl", "low income"]),
        "minority": ("As minority: NMDFC loan schemes and minority scholarships available.",
                     ["minority", "nmdfc", "waqf", "scholarship"]),
        "bpl":      ("As BPL household: PM-JAY, PDS ration card, and Antyodaya schemes apply.",
                     ["bpl", "below poverty", "antyodaya", "ration"]),
    }
    if community in caste_advice:
        tip, kws = caste_advice[community]
        advice.append(tip)
        schemes += find(kws, n=2)

    if religion not in ("all", "any", "hindu", ""):
        schemes += find([religion, "minority", "welfare", "scholarship"], n=2)

    if state and state.lower() not in ("", "other", "all india"):
        advice.append(f"Showing schemes for {state} and All-India schemes. State-specific schemes prioritised.")
        schemes += find(["welfare", "subsidy", "scholarship", "assistance", "yojana"], n=2)

    seen, unique_schemes = set(), []
    for s in schemes:
        nm = s.get("name", "").strip()
        if nm and nm not in seen:
            seen.add(nm)
            unique_schemes.append(s)

    savings_plan = build_savings_plan(user_data, priority_weights)

    return {
        "risk_level": risk_level,
        "financial_category": financial_category.replace("_", " "),
        "priority_weights":   priority_weights,
        "schemes": unique_schemes[:16],
        "advice": advice,
        "alerts": alerts,
        "savings_plan": savings_plan,
        "monthly_breakdown": monthly_breakdown,
        "deficit_strategies": deficit_strategies,
    }
