"""Stage 3: turn raw columns into model-ready features.

Everything here is wrapped into one scikit-learn Pipeline, so exactly the same
steps run at training time and at prediction time (train-serve consistency).
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def add_engineered_features(df):
    """Create the two engineered features. Uses only mid-semester information."""
    df = df.copy()
    # 1. Engagement index: attendance, participation and assignments on a common 0-1 scale
    df["Engagement_Index"] = (
        df["Attendance_Percentage"] / 100
        + df["Class_Participation"] / 10
        + df["Assignments_Completed"] / 10
    ) / 3
    # 2. Completion rate: share of the 15 assessable tasks (10 assignments + 5 projects) submitted
    df["Completion_Rate"] = (df["Assignments_Completed"] + df["Projects_Submitted"]) / 15
    return df


def build_preprocessor():
    """Engineered features, then fill gaps, scale numbers and encode categories."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),  # medians learned from training data only
        ("scale", StandardScaler()),                    # mean and spread learned from training data only
    ])
    transformers = [("num", numeric, NUMERIC_FEATURES)]
    if CATEGORICAL_FEATURES:
        categorical = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("cat", categorical, CATEGORICAL_FEATURES))

    return Pipeline([
        ("engineer", FunctionTransformer(add_engineered_features)),
        ("prepare", ColumnTransformer(transformers, remainder="drop")),
    ])
