"""Stage 4: split the data, then train a baseline and two candidate models."""
import json
import os
from datetime import datetime, timezone

import joblib
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from config import ARTIFACTS_DIR, DATA_PATH, RANDOM_STATE, TARGET, TEST_SIZE
from features import build_preprocessor
from ingest import load_data
from validate import validate


    """Stratified split: train and test keep the same mix of the four classes."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def main():
    df = load_data(DATA_PATH)
    problems = validate(df)
    if problems:
        raise SystemExit(f"Stopping: data failed validation: {problems}")

    X_train, X_test, y_train, y_test = split(df)

    models = {
        # Baseline: always predicts the most common class
        "baseline": DummyClassifier(strategy="most_frequent"),
        # Candidate: interpretable model; class_weight balances the rare 'Poor' class
        "candidate": LogisticRegression(max_iter=1000, class_weight="balanced"),
        # Second candidate: flexible non-linear model, to test whether a more powerful
        # algorithm finds signal the linear model missed
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=RANDOM_STATE),
    }

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    for name, model in models.items():
        pipeline = Pipeline([("preprocess", build_preprocessor()), ("model", model)])
        pipeline.fit(X_train, y_train)  # preprocessing is fitted on training data only
        joblib.dump(pipeline, f"{ARTIFACTS_DIR}/{name}_model.joblib")
        print(f"Trained and saved {name} model")

    run_info = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_path": DATA_PATH,
        "rows_train": len(X_train),
        "rows_test": len(X_test),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "sklearn_version": sklearn.__version__,
        "candidate_params": models["candidate"].get_params(),
        "random_forest_params": models["random_forest"].get_params(),
    }
    with open(f"{ARTIFACTS_DIR}/training_run.json", "w") as f:
        json.dump(run_info, f, indent=2, default=str)
    print("Saved training run record to artifacts/training_run.json")


if __name__ == "__main__":
    main()
