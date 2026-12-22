import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import pickle
import os

INDIAN_STATES = [
    'Maharashtra', 'Karnataka', 'Tamil Nadu', 'Rajasthan', 'Gujarat', 'Punjab',
    'Uttar Pradesh', 'West Bengal', 'Odisha', 'Kerala', 'Delhi', 'Andhra Pradesh',
    'Telangana', 'Bihar', 'Jharkhand', 'Assam', 'Goa', 'Himachal Pradesh',
    'Uttarakhand', 'Chhattisgarh', 'Madhya Pradesh', 'Haryana', 'Jammu',
    'Manipur', 'Meghalaya', 'Mizoram', 'Nagaland', 'Tripura',
    'Arunachal Pradesh', 'Sikkim', 'Puducherry', 'Chandigarh', 'Ladakh', 'Other'
]
COMMUNITIES = ['all', 'sc', 'st', 'obc', 'minority', 'brahmin', 'general']
RELIGIONS   = ['any', 'hindu', 'muslim', 'christian', 'sikh', 'buddhist', 'jain', 'parsi']

def load_and_adapt_dataset(filepath="data/financial_data.csv"):
    df = pd.read_csv(filepath)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    np.random.seed(42)
    n = len(df)

    df["Num_Children"]  = np.random.randint(0, 4, n)
    df["Marital_Status"]  = np.random.choice(["Single", "Married", "Divorced"], n, p=[0.3, 0.6, 0.1])
    df["Housing_Status"] = np.random.choice(["Own", "Rent"], n, p=[0.45, 0.55])
    df["Has_Business_Plan"]  = np.random.choice([0, 1], n, p=[0.8, 0.2])
    df["Has_Retirement_Plan"] = np.random.choice([0, 1], n, p=[0.6, 0.4])
    df["Current_Investments"] = np.random.choice(["None", "FD", "Mutual_Funds", "Stocks", "Gold", "PPF"],n, p=[0.3, 0.2, 0.2, 0.1, 0.1, 0.1])
   
    state_probs = [
        0.09, 0.05, 0.06, 0.06, 0.05, 0.023, 0.16, 0.07, 0.035, 0.028,
        0.013, 0.04, 0.029, 0.084, 0.027, 0.026, 0.006, 0.006, 0.008, 0.021,
        0.06, 0.021, 0.01, 0.002, 0.002, 0.001, 0.002, 0.003, 0.001, 0.001,
        0.001, 0.001, 0.001, 0.02
    ]
    state_probs = [p / sum(state_probs) for p in state_probs]
    df["State"]     = np.random.choice(INDIAN_STATES, n, p=state_probs)
    df["Community"] = np.random.choice(
        COMMUNITIES, n, p=[0.30, 0.16, 0.085, 0.27, 0.14, 0.04, 0.005]
    )
    df["Religion"]  = np.random.choice(
        RELIGIONS, n, p=[0.011, 0.795, 0.141, 0.023, 0.017, 0.008, 0.004, 0.001]
    )

    df["Has_Disability"] = np.random.choice([0, 1], n, p=[0.978, 0.022])

    df["Annual_Income"] = df["Income"] * 12
    df["Monthly_EMI"]   = df["Loan_Repayment"]

    df["Debt_to_Income_Ratio"] = (df["Loan_Repayment"] / df["Income"]).clip(0, 1)
    expense_cols = ["Rent","Loan_Repayment","Insurance","Groceries","Transport",
                    "Eating_Out","Entertainment","Utilities","Healthcare","Education","Miscellaneous"]
    df["Total_Expenses"]  = df[expense_cols].sum(axis=1)
    df["Savings_Capacity"]  = ((df["Income"] - df["Total_Expenses"]) / df["Income"]).clip(0, 1)
    df["Expense_Ratio"]  = (df["Total_Expenses"] / df["Income"]).clip(0, 2)
    df["Dependent_Burden"]  = df["Dependents"] + (df["Num_Children"] * 0.5)
    df["Housing_Cost_Ratio"]= (df["Rent"] / df["Income"]).clip(0, 1)

    risk = (
        df["Debt_to_Income_Ratio"]  * 30 +df["Housing_Cost_Ratio"] * 25 +(df["Dependent_Burden"] / 6).clip(0, 1) * 20 +df["Expense_Ratio"].clip(0, 1) * 15 +(1 - df["Savings_Capacity"]) * 10
    )
    df["Risk_Score"] = risk * 100
    p33 = df["Risk_Score"].quantile(0.33)
    p66 = df["Risk_Score"].quantile(0.66)

    def assign_risk(s):
        return "Low" if s < p33 else ("Medium" if s < p66 else "High")
    def assign_cat(row):
        if row["Savings_Capacity"] > 0.3 and row["Debt_to_Income_Ratio"] < 0.2:
            return "Wealth_Builder"
        elif row["Savings_Capacity"] > 0.1 and row["Debt_to_Income_Ratio"] < 0.4:
            return "Stable"
        elif row["Debt_to_Income_Ratio"] > 0.5:
            return "Debt_Stressed"
        else:
            return "Tight_Budget"

    df["Risk_Level"] = df["Risk_Score"].apply(assign_risk)
    df["Financial_Category"] = df.apply(assign_cat, axis=1)

    print("\nRisk Level distribution:"); print(df["Risk_Level"].value_counts())
    print("\nFinancial Category distribution:"); print(df["Financial_Category"].value_counts())
    return df


def encode_features(df):
    df_enc = df.copy()
    cat_cols = [
        "Occupation","City_Tier","Marital_Status","Housing_Status",
        "Current_Investments","State","Community","Religion"
    ]
    encoders = {}
    for col in cat_cols:
        if col not in df_enc.columns: continue
        le = LabelEncoder()
        df_enc[col + "_enc"] = le.fit_transform(df_enc[col].astype(str))
        encoders[col] = le
    os.makedirs("models", exist_ok=True)
    with open("models/label_encoders.pkl", "wb") as f:
        pickle.dump(encoders, f)
    return df_enc, encoders

def get_feature_columns():
    return [
        "Income","Age","Dependents","Num_Children",
        "Loan_Repayment","Insurance","Rent","Groceries","Transport","Healthcare","Education",
        "Debt_to_Income_Ratio","Savings_Capacity","Expense_Ratio",
        "Dependent_Burden","Housing_Cost_Ratio",
        "Has_Business_Plan","Has_Retirement_Plan","Has_Disability",
        "Marital_Status_enc","Housing_Status_enc","Occupation_enc","City_Tier_enc",
        "Current_Investments_enc","State_enc","Community_enc","Religion_enc",
    ]

if __name__ == "__main__":
    df = load_and_adapt_dataset()
    df_enc, encoders = encode_features(df)
    df_enc.to_csv("data/processed_data.csv", index=False)
    print(f"\nProcessed dataset saved. Final shape: {df_enc.shape}")
