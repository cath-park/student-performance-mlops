# Student performance MLOps pipeline

A reproducible machine learning pipeline that predicts a student's end-of-semester performance band (Poor, Average, Good or Excellent) at mid-semester, so student support staff can prioritise offers of help. Predictions are a prompt for human follow-up, not a decision about any student.

## Project structure

| Folder / file | Purpose |
|---|---|
| `data/` | Raw dataset (`student_performance.csv`) and sample new students (`new_students.csv`) |
| `src/config.py` | All settings in one place: target, features, excluded columns, split size, random seed |
| `src/ingest.py` | Loads the raw data |
| `src/validate.py` | Data-quality checks; stops the pipeline if any fail |
| `src/features.py` | Engineered features and preprocessing pipeline |
| `src/train.py` | Trains a baseline and a candidate model |
| `src/evaluate.py` | Compares models on the held-out test set |
| `src/predict.py` | Generates predictions for new data |
| `tests/` | Automated tests (pytest) |
| `artifacts/` | Saved models, metrics, validation report, training record, predictions |
| `.github/workflows/tests.yml` | GitHub Actions workflow that runs validation and tests on every push |

## Set-up

Requires Python 3.13 and Git.

    git clone https://github.com/cath-park/student-performance-mlops.git
    cd student-performance-mlops
    pip install -r requirements.txt

Package versions are pinned in `requirements.txt` so the environment can be recreated exactly.

## Running the pipeline

Run these in order from the project folder:

    python src/validate.py     # 1. check the raw data
    python src/train.py        # 2. train baseline and candidate models
    python src/evaluate.py     # 3. compare models, save metrics
    python src/predict.py      # 4. predict for data/new_students.csv
    pytest -v                  # 5. run the automated tests

To predict for a different file:

    python src/predict.py path/to/input.csv path/to/output.csv

The input file must contain: Age, Attendance_Percentage, Assignments_Completed, Class_Participation, Midterm_Grade, Study_Hours_per_Week, Projects_Submitted.

## Outputs (in `artifacts/`)

| File | Contents |
|---|---|
| `validation_report.txt` | Result of the data-quality checks |
| `baseline_model.joblib`, `candidate_model.joblib` | Saved pipelines (feature engineering, preprocessing and model together) |
| `training_run.json` | Training record: timestamp, data path, split, seed, library version, model parameters |
| `metrics.json` | Evaluation results for both models, including results by gender |
| `predictions.csv` | Predicted band and probability of "Poor" for each new student |

## Key design choices

- **Prediction time:** mid-semester, just after midterm results. Only information available at that point is used.
- **Excluded columns:** Final_Grade, the three teaching-survey ratings and Teaching_Effectiveness (not available at prediction time); Student_ID (identifier only); Gender (not used as a predictor, kept only to check fairness). Reasons are recorded in `src/config.py`.
- **Evaluation:** stratified 80/20 train–test split with a fixed random seed (42), comparing a most-frequent-class baseline with a logistic regression model.

## Limitations

The dataset appears to be synthetic and shows only a weak link between inputs and outcomes, so model performance is low. This pipeline demonstrates engineering practice and is not suitable for real decisions about students without further validation, consultation with affected groups and governance approval.
