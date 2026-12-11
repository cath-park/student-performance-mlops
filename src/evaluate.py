"""Stage 5: compare the baseline and candidates on the held-out test set."""
import json

import joblib
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score

from config import ARTIFACTS_DIR, CLASSES, DATA_PATH
from ingest import load_data
from train import split


def main():
    df = load_data(DATA_PATH)
    _, X_test, _, y_test = split(df)  # same random_state, so the identical test set

    results = {}
    for name in ["baseline", "candidate", "random_forest"]:
        model = joblib.load(f"{ARTIFACTS_DIR}/{name}_model.joblib")
        y_pred = model.predict(X_test)
        results[name] = {
            "macro_f1": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 3),
            "balanced_accuracy": round(balanced_accuracy_score(y_test, y_pred), 3),
            "accuracy": round(accuracy_score(y_test, y_pred), 3),
            "recall_poor": round(classification_report(
                y_test, y_pred, labels=CLASSES, output_dict=True, zero_division=0)["Poor"]["recall"], 3),
        }
        print(f"\n=== {name.upper()} ===")
        print(classification_report(y_test, y_pred, labels=CLASSES, zero_division=0))
        print("Confusion matrix (rows = actual, columns = predicted):", CLASSES)
        print(confusion_matrix(y_test, y_pred, labels=CLASSES))

        if name != "baseline":
            # Fairness check: does performance differ by gender?
            by_group = {}
            for group in sorted(X_test["Gender"].unique()):
                mask = X_test["Gender"] == group
                by_group[group] = {
                    "n": int(mask.sum()),
                    "macro_f1": round(f1_score(y_test[mask], y_pred[mask], average="macro", zero_division=0), 3),
                }
            results[f"{name}_by_gender"] = by_group
            print(f"\n{name} macro F1 by gender:", by_group)

    with open(f"{ARTIFACTS_DIR}/metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved metrics to artifacts/metrics.json")


if __name__ == "__main__":
    main()
