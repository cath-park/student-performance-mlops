"""Settings shared by every stage, so they are defined once and versioned in Git."""

DATA_PATH = "data/student_performance.csv"
ARTIFACTS_DIR = "artifacts"

TARGET = "Student_Performance"
CLASSES = ["Poor", "Average", "Good", "Excellent"]

# Prediction time: mid-semester, just after midterm results are released.
# Only information available at that point may be used as a feature.
NUMERIC_FEATURES = [
    "Age", "Attendance_Percentage", "Assignments_Completed", "Class_Participation",
    "Midterm_Grade", "Study_Hours_per_Week", "Projects_Submitted",
    # engineered in features.py
    "Engagement_Index", "Completion_Rate",
]
CATEGORICAL_FEATURES = []

# Excluded columns and why (keep this list in step with the report)
EXCLUDED = {
    "Student_ID": "identifier only, carries no meaning",
    "Final_Grade": "not known until end of semester (future information leakage)",
    "Teaching_Clarity": "teaching survey collected at end of semester",
    "Teaching_Helpfulness": "teaching survey collected at end of semester",
    "Feedback_Timeliness": "teaching survey collected at end of semester",
    "Teaching_Effectiveness": "summary of the end-of-semester teaching survey",
    "Gender": "excluded as a predictor; kept only to check fairness of errors",
}

TEST_SIZE = 0.2
RANDOM_STATE = 42
