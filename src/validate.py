"""Stage 2: check the raw data is fit to use before anything is trained on it."""
import os
import pandas as pd
from ingest import load_data

EXPECTED_COLUMNS = {
    "Student_ID", "Age", "Gender", "Attendance_Percentage", "Assignments_Completed",
    "Class_Participation", "Midterm_Grade", "Final_Grade", "Study_Hours_per_Week",
    "Projects_Submitted", "Teaching_Clarity", "Teaching_Helpfulness",
    "Feedback_Timeliness", "Student_Performance", "Teaching_Effectiveness",
}

NUMERIC_RANGES = {
    "Age": (16, 80), "Attendance_Percentage": (0, 100),
    "Assignments_Completed": (0, 10), "Class_Participation": (0, 10),
    "Midterm_Grade": (0, 100), "Final_Grade": (0, 100),
    "Study_Hours_per_Week": (0, 80), "Projects_Submitted": (0, 5),
    "Teaching_Clarity": (1, 5), "Teaching_Helpfulness": (1, 5),
    "Feedback_Timeliness": (1, 5),
}

ALLOWED_CATEGORIES = {
    "Gender": {"Female", "Male", "Other"},
    "Student_Performance": {"Poor", "Average", "Good", "Excellent"},
    "Teaching_Effectiveness": {"Low", "Moderate", "High"},
}


def validate(df):
    """Return a list of problems. An empty list means the data passed."""
    problems = []

    missing = EXPECTED_COLUMNS - set(df.columns)
    extra = set(df.columns) - EXPECTED_COLUMNS
    if missing:
        problems.append(f"Missing columns: {sorted(missing)}")
    if extra:
        problems.append(f"Unexpected columns: {sorted(extra)}")

    for col, (low, high) in NUMERIC_RANGES.items():
        if col not in df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            problems.append(f"{col} should be numeric but is {df[col].dtype}")
            continue
        out_of_range = ((df[col] < low) | (df[col] > high)).sum()
        if out_of_range:
            problems.append(f"{col}: {out_of_range} values outside {low}-{high}")

    for col, allowed in ALLOWED_CATEGORIES.items():
        if col in df.columns:
            unexpected = set(df[col].dropna()) - allowed
            if unexpected:
                problems.append(f"{col}: unexpected values {sorted(unexpected)}")

    n_missing = int(df.isna().sum().sum())
    if n_missing:
        problems.append(f"{n_missing} missing values")
    if df.duplicated().sum():
        problems.append(f"{df.duplicated().sum()} fully duplicated rows")
    if df["Student_ID"].duplicated().sum():
        problems.append(f"{df['Student_ID'].duplicated().sum()} repeated Student_IDs")

    return problems


if __name__ == "__main__":
    df = load_data()
    problems = validate(df)

    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/validation_report.txt", "w") as f:
        f.write("PASSED: no problems found\n" if not problems else "\n".join(problems))

    if problems:
        print("VALIDATION FAILED:")
        for p in problems:
            print(" -", p)
        raise SystemExit(1)
    print("Validation passed: columns, types, ranges, categories, missing values and duplicates all OK")
