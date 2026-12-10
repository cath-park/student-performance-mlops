"""Stage 6: reusable batch prediction for new students.

Loads the saved candidate pipeline, so new data goes through exactly the same
feature engineering and preprocessing that was fitted during training.
Usage: python src/predict.py [input_csv] [output_csv]
"""
import sys

import joblib
import pandas as pd

from config import ARTIFACTS_DIR

REQUIRED_INPUTS = [
    "Age", "Attendance_Percentage", "Assignments_Completed", "Class_Participation",
    "Midterm_Grade", "Study_Hours_per_Week", "Projects_Submitted",
]


def predict(input_path, output_path):
    new_data = pd.read_csv(input_path)

    missing = [c for c in REQUIRED_INPUTS if c not in new_data.columns]
    if missing:
        raise SystemExit(f"Stopping: input is missing required columns {missing}")

    model = joblib.load(f"{ARTIFACTS_DIR}/candidate_model.joblib")
    predictions = model.predict(new_data)
    prob_poor = model.predict_proba(new_data)[:, list(model.classes_).index("Poor")]

    out = pd.DataFrame({
        "Student_ID": new_data.get("Student_ID", pd.Series(range(len(new_data)))),
        "predicted_performance": predictions,
        "probability_poor": prob_poor.round(3),
    })
    out.to_csv(output_path, index=False)
    print(f"Wrote {len(out)} predictions to {output_path}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    input_path = sys.argv[1] if len(sys.argv) > 1 else "data/new_students.csv"
    output_path = sys.argv[2] if len(sys.argv) > 2 else f"{ARTIFACTS_DIR}/predictions.csv"
    predict(input_path, output_path)
