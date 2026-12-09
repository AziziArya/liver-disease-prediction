"""Predict liver-disease probability for patients in a CSV with the saved best model.

    python -m liver_prediction.predict --model models/best_model.joblib --csv new_patients.csv

The CSV needs these columns (correct names, see README):
age, gender, tot_bilirubin, direct_bilirubin, alkphos, sgpt, sgot, tot_proteins, albumin, ag_ratio
"""
from __future__ import annotations

import argparse

import joblib
import pandas as pd

from .data import FEATURES_RAW
from .features import add_features


def predict(model_path: str, patients: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURES_RAW if c not in patients.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    bundle = joblib.load(model_path)
    X = add_features(patients[FEATURES_RAW])[bundle["features"]]
    out = patients.copy()
    out["liver_disease_probability"] = bundle["model"].predict_proba(X)[:, 1]
    out["prediction"] = (out["liver_disease_probability"] >= 0.5).map({True: "liver patient", False: "no liver disease"})
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Predict liver disease probability (educational model, not for diagnosis)")
    p.add_argument("--model", default="models/best_model.joblib")
    p.add_argument("--csv", required=True)
    p.add_argument("--out", help="optional output CSV")
    a = p.parse_args(argv)
    res = predict(a.model, pd.read_csv(a.csv))
    print(res[["age", "gender", "liver_disease_probability", "prediction"]].round(3).to_string(index=False))
    if a.out:
        res.to_csv(a.out, index=False)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
