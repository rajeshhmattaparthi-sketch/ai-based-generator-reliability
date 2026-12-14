"""AI-Based Generator Reliability
Predicts generator failure risk from sensor readings and reports reliability.
Install: pip install numpy pandas scikit-learn
Run:     python generator_reliability.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

FEATURES = ["temperature_C", "vibration_mm_s", "voltage_V",
            "load_percent", "oil_pressure_bar", "running_hours"]


def make_data(n=3000, seed=42):
    """Simulated sensor data. Replace with real generator records if available."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "temperature_C": rng.normal(75, 12, n),
        "vibration_mm_s": rng.gamma(4, 0.8, n),
        "voltage_V": rng.normal(415, 12, n),
        "load_percent": rng.uniform(20, 110, n),
        "oil_pressure_bar": rng.normal(4, 0.7, n),
        "running_hours": rng.uniform(0, 20000, n),
    })
    # Failure becomes more likely as operating conditions get worse
    score = (0.09 * (df.temperature_C - 85)
             + 0.7 * (df.vibration_mm_s - 5)
             + 0.05 * (abs(df.voltage_V - 415) - 15)
             + 0.04 * (df.load_percent - 90)
             - 1.2 * (df.oil_pressure_bar - 3.2)
             + 0.00012 * (df.running_hours - 12000)
             - 1.0)
    df["failure"] = rng.binomial(1, 1 / (1 + np.exp(-score)))
    return df


def train_model(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["failure"], test_size=0.2,
        stratify=df["failure"], random_state=42)
    model = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5,
        class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    print("=== Model Performance ===")
    print(f"Accuracy: {accuracy_score(y_test, pred):.2%}")
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, target_names=["Healthy", "Failure"]))

    print("=== Feature Importance ===")
    for name, value in sorted(zip(FEATURES, model.feature_importances_),
                              key=lambda item: -item[1]):
        print(f"{name:18s} {value:.3f}")
    return model


def reliability_metrics(operating_hours, failures, repair_hours, mission_hours):
    """Standard reliability formulas, assuming a constant failure rate."""
    mtbf = operating_hours / failures
    mttr = repair_hours / failures
    availability = mtbf / (mtbf + mttr)
    reliability = np.exp(-mission_hours / mtbf)
    return mtbf, mttr, availability, reliability


def predict_generator(model, reading):
    risk = model.predict_proba(pd.DataFrame([reading])[FEATURES])[0, 1]
    if risk < 0.3:
        status, action = "HEALTHY", "Continue normal operation."
    elif risk < 0.6:
        status, action = "WARNING", "Schedule an inspection soon."
    else:
        status, action = "CRITICAL", "Stop safely and carry out maintenance."
    print(f"\nFailure risk score: {risk:.1%}\nStatus: {status}\nAction: {action}")


def ask_reading():
    print("\n=== Enter Generator Readings ===")
    reading = {}
    for name in FEATURES:
        while True:
            try:
                reading[name] = float(input(f"{name}: "))
                break
            except ValueError:
                print("Please enter a number.")
    return reading


if __name__ == "__main__":
    model = train_model(make_data())

    # Example history: 8760 h operation, 4 failures, 32 h total repair time
    mtbf, mttr, availability, reliability = reliability_metrics(8760, 4, 32, 720)
    print("\n=== Generator Reliability ===")
    print(f"MTBF: {mtbf:.1f} h")
    print(f"MTTR: {mttr:.1f} h")
    print(f"Availability: {availability:.2%}")
    print(f"Reliability for 720 h: {reliability:.2%}")

    predict_generator(model, ask_reading())
