"""Automated quality checks. Run with: pytest -v"""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from config import CLASSES, DATA_PATH, TARGET
from features import add_engineered_features, build_preprocessor
from ingest import load_data
from validate import validate


def test_clean_data_passes_validation():
    assert validate(load_data(DATA_PATH)) == []


def test_missing_column_is_caught():
    df = load_data(DATA_PATH).drop(columns=["Midterm_Grade"])
    assert any("Missing columns" in p for p in validate(df))


def test_out_of_range_value_is_caught():
    df = load_data(DATA_PATH)
    df.loc[0, "Attendance_Percentage"] = 150
    assert any("Attendance_Percentage" in p for p in validate(df))


def test_unexpected_category_is_caught():
    df = load_data(DATA_PATH)
    df.loc[0, "Student_Performance"] = "Brilliant"
    assert any("unexpected values" in p for p in validate(df))


def test_duplicate_rows_are_caught():
    df = load_data(DATA_PATH)
    df = pd.concat([df, df.head(1)])
    assert any("duplicated" in p for p in validate(df))


def test_engineered_features_stay_between_0_and_1():
    df = add_engineered_features(load_data(DATA_PATH))
    for col in ["Engagement_Index", "Completion_Rate"]:
        assert df[col].between(0, 1).all()


def test_pipeline_predicts_only_known_classes():
    df = load_data(DATA_PATH)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    pipe = Pipeline([("preprocess", build_preprocessor()),
                     ("model", LogisticRegression(max_iter=1000))]).fit(X, y)
    new_rows = X.head(5).drop(columns=["Final_Grade"])  # new data won't have post-prediction fields
    assert set(pipe.predict(new_rows)) <= set(CLASSES)
