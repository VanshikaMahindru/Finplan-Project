from flask import Flask, render_template, request, jsonify
import os, json, hashlib, datetime

app = Flask(__name__)

PROFILES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "user_profiles.json")

def _load_profiles():
    if os.path.exists(PROFILES_FILE):
        try:
            with open(PROFILES_FILE) as f: return json.load(f)
        except Exception: pass
    return {}

def _save_profiles(profiles):
    os.makedirs(os.path.dirname(PROFILES_FILE), exist_ok=True)
    with open(PROFILES_FILE, "w") as f: json.dump(profiles, f, indent=2)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_route():
    try:
        from predict import predict
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data received"}), 400
        for field in ["income", "age"]:
            if field not in data:
                return jsonify({"error": f"Missing required field: {field}"}), 400

        try:
            age  = int(data["age"])
            inc  = float(data["income"])
            dep  = int(data.get("dependents", 0))
            nch  = int(data.get("num_children", 0))
        except (ValueError, TypeError) as e:
            return jsonify({"error": f"Invalid numeric value: {e}"}), 400

        if age < 18 or age > 120:
            return jsonify({"error": "Age must be between 18 and 120"}), 400
        if inc <= 0:
            return jsonify({"error": "Income must be greater than 0"}), 400
        if dep > 20:
            return jsonify({"error": "Dependents cannot exceed 200"}), 400
        if nch > 20:
            return jsonify({"error": "Number of children cannot exceed 20"}), 400

        marital = data.get("marital_status", "Single")
        if marital != "Married" or nch == 0:
            data["child_plan_education"] = False
            data["child_plan_marriage"] = False
            data["child_plan_abroad"] = False
        if marital != "Married":
            data["num_children"] = 0

        has_any_ins = bool(data.get("has_life_insurance")) or bool(data.get("has_health_insurance"))
        if not has_any_ins:
            for k in ["life_insurance_premium","health_insurance_premium","total_insurance_monthly","insurance"]:
                data[k] = 0

        data["has_disability"] = bool(data.get("has_disability", False))
        data["disability_types"] = list(data.get("disability_types", []))

        result = predict(data)
        if "validation_errors" in result:
            return jsonify({"validation_errors": result["validation_errors"]}), 422
        return jsonify(result)

    except FileNotFoundError:
        return jsonify({"error": "Models not trained yet. Run: python train.py"}), 500
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/save-profile", methods=["POST"])
def save_profile_route():
    try:
        data = request.get_json()
        if not data: return jsonify({"error": "No data"}), 400
        key = hashlib.md5(
            f"{data.get('age','')}_{int(float(data.get('income',0))/10000)}_{data.get('marital_status','')}".encode()
        ).hexdigest()[:12]
        profiles = _load_profiles()
        profiles[key] = {
            "religion": str(data.get("religion", "")).strip(),
            "caste": str(data.get("caste", "")).strip(),
            "community": str(data.get("community", "")).strip(),
            "state": str(data.get("state", "")).strip(),
            "has_disability": bool(data.get("has_disability", False)),
            "disability_types": list(data.get("disability_types", [])),
            "updated": datetime.datetime.now(datetime.UTC).isoformat(),
        }
        _save_profiles(profiles)
        return jsonify({"status": "saved", "profile_id": key})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/health")
def health():
    return jsonify({
        "status":  "ok",
        "version": "7.0",
        "dataset": "schemes_mod.csv",
        "schemes": "3400 rows",
        "features": [
            "Numeric MaxFinancialBenefit, MinAge, MaxAnnualIncome",
            "DisabilityRelevance + DisabilityType filtering",
        ],
    })

if __name__ == "__main__":
    print("Personal Financial Advisor System")
    app.run(debug=True, port=5000)