"""Fast checks of the data fix, the features and the prediction script."""
import os

import numpy as np
import pandas as pd
import pytest

from liver_prediction.data import HEADER_FIX, TARGET, load_ilpd, sanity_check
from liver_prediction.features import SKEWED, add_features

ROOT = os.path.dirname(os.path.dirname(__file__))
CSV = os.path.join(ROOT, "data", "ilpd.csv")


@pytest.fixture(scope="module")
def df():
    return load_ilpd(CSV)


def test_shape_target_and_duplicates(df):
    assert len(load_ilpd(CSV, drop_duplicates=False)) == 583
    assert len(df) == 570                                   # 13 exact duplicates removed
    assert df[TARGET].value_counts().to_dict() == {1: 406, 0: 164}


def test_header_fix_matches_physiological_ranges(df):
    sanity_check(df)                                        # raises if the mapping were wrong
    assert df["albumin"].max() < 6 and df["sgpt"].max() > 1000


def test_raw_header_would_fail_sanity_check():
    raw = pd.read_csv(CSV)
    renamed_wrong = raw.rename(columns={"is_patient": TARGET})   # header taken at face value
    with pytest.raises(AssertionError):
        sanity_check(renamed_wrong)


def test_header_fix_is_a_permutation():
    assert sorted(HEADER_FIX) == sorted(HEADER_FIX.values())


def test_patients_have_higher_bilirubin(df):
    med = df.groupby(TARGET)["tot_bilirubin"].median()
    assert med[1] > med[0]                                  # sanity of the target direction


def test_features(df):
    X = add_features(df)
    assert X.shape == (570, 12)
    for c in SKEWED:
        assert np.allclose(X[f"log_{c}"], np.log1p(df[c]))
    assert (X["indirect_bilirubin"] >= 0).all()
    assert X.isna().sum().sum() == 4                        # only the 4 missing A/G ratios
    assert set(X["is_male"].unique()) == {0, 1}


def test_bad_csv_rejected(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1]}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        load_ilpd(str(p))


def test_predict_roundtrip(df, tmp_path):
    import joblib
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline

    from liver_prediction.predict import predict

    X = add_features(df)
    model = make_pipeline(SimpleImputer(strategy="median"),
                          ExtraTreesClassifier(n_estimators=20, random_state=0)).fit(X, df[TARGET])
    path = tmp_path / "m.joblib"
    joblib.dump({"model": model, "features": list(X.columns), "name": "test"}, path)
    out = predict(str(path), df.drop(columns=TARGET).head(10))
    assert out["liver_disease_probability"].between(0, 1).all() and len(out) == 10
    with pytest.raises(ValueError):
        predict(str(path), df[["age"]])
