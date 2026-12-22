import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder
import pickle
import os

from preprocess import load_and_adapt_dataset, encode_features, get_feature_columns

def train_model():
    df = load_and_adapt_dataset("data/financial_data.csv")
    df_enc, encoders = encode_features(df)

    features = get_feature_columns()
    features = [f for f in features if f in df_enc.columns]

    X = df_enc[features]
    y_risk     = df_enc["Risk_Level"]
    y_category = df_enc["Financial_Category"]

    le_risk = LabelEncoder()
    le_cat  = LabelEncoder()
    y_risk_enc = le_risk.fit_transform(y_risk)
    y_cat_enc  = le_cat.fit_transform(y_category)

    print(f"Features used: {len(features)}")
    print(f"Risk classes: {le_risk.classes_}")
    print(f"Category classes: {le_cat.classes_}")

    X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
        X, y_risk_enc, y_cat_enc, test_size=0.2, random_state=42, stratify=y_risk_enc
    )
    print(f"Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

    dt_risk = DecisionTreeClassifier(
        max_depth=8,
        min_samples_split=50,
        min_samples_leaf=20,
        random_state=42,
        class_weight="balanced"
    )
    dt_risk.fit(X_train, yr_train)

    dt_cat = DecisionTreeClassifier(
        max_depth=8,
        min_samples_split=50,
        min_samples_leaf=20,
        random_state=42,
        class_weight="balanced"
    )
    dt_cat.fit(X_train, yc_train)

    rf_risk = RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=42,
        class_weight="balanced", n_jobs=-1
    )
    rf_risk.fit(X_train, yr_train)

    rf_cat = RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=42,
        class_weight="balanced", n_jobs=-1
    )
    rf_cat.fit(X_train, yc_train)

    for name, model, y_t, le in [
        ("Decision Tree - Risk Level", dt_risk, yr_test, le_risk),
        ("Random Forest - Risk Level", rf_risk, yr_test, le_risk),
        ("Decision Tree - Financial Cat.", dt_cat,  yc_test, le_cat),
        ("Random Forest - Financial Cat.", rf_cat,  yc_test, le_cat),
    ]:
        preds = model.predict(X_test)
        acc   = accuracy_score(y_t, preds)
        print(f"{'─'*50}")
        print(f"Model : {name}")
        print(f"Accuracy: {acc:.4f} ({acc*100:.1f}%)")
        print(classification_report(y_t, preds, target_names=le.classes_))

    cv_scores = cross_val_score(dt_risk, X, y_risk_enc, cv=5, scoring="accuracy")
    print(f"\nDecision Tree Risk CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    print("\nTop 10 Feature Importances (Random Forest - Risk):")
    fi = pd.Series(rf_risk.feature_importances_, index=features).sort_values(ascending=False)
    print(fi.head(10).to_string())

    os.makedirs("models", exist_ok=True)
    with open("models/dt_risk_model.pkl", "wb") as f: 
        pickle.dump(dt_risk, f)
    with open("models/dt_cat_model.pkl", "wb") as f: 
        pickle.dump(dt_cat, f)
    with open("models/rf_risk_model.pkl", "wb") as f: 
        pickle.dump(rf_risk, f)
    with open("models/rf_cat_model.pkl", "wb") as f: 
        pickle.dump(rf_cat, f)
    with open("models/le_risk.pkl", "wb") as f: 
        pickle.dump(le_risk, f)
    with open("models/le_cat.pkl", "wb") as f: 
        pickle.dump(le_cat, f)
    with open("models/feature_columns.pkl","wb") as f: 
        pickle.dump(features, f)

    print("\nAll models saved to /models/")
    
    return dt_risk, rf_risk, le_risk, le_cat, features

if __name__ == "__main__":
    train_model()