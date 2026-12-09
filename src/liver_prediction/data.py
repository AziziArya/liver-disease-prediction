"""Loading the ILPD CSV correctly.

The commonly shared CSV (Kaggle / this repo's data/ilpd.csv) has a header whose last six
names are in the wrong order. Values follow the UCI variable order
(Age, Gender, TB, DB, Alkphos, Sgpt, Sgot, TP, ALB, A/G Ratio, Selector) — e.g. the column
labelled "albumin" holds values up to 2000 (that is ALT/SGPT, an enzyme in IU/L), while the
column labelled "sgpt" holds 2.7–9.6 (that is total protein in g/dL).
Source of the order: https://archive.ics.uci.edu/dataset/225 (DOI 10.24432/C5D02C).
"""
from __future__ import annotations

import pandas as pd

# header name in the CSV  ->  what the values really are (UCI order)
HEADER_FIX = {
    "tot_proteins": "alkphos",   # Alkaline Phosphotase (IU/L)
    "albumin": "sgpt",           # ALT  (IU/L)
    "ag_ratio": "sgot",          # AST  (IU/L)
    "sgpt": "tot_proteins",      # Total proteins (g/dL)
    "sgot": "albumin",           # Albumin (g/dL)
    "alkphos": "ag_ratio",       # Albumin / Globulin ratio
}

FEATURES_RAW = ["age", "gender", "tot_bilirubin", "direct_bilirubin", "alkphos", "sgpt", "sgot",
                "tot_proteins", "albumin", "ag_ratio"]
TARGET = "liver_disease"   # 1 = liver patient, 0 = no liver disease


def load_ilpd(path: str, drop_duplicates: bool = True) -> pd.DataFrame:
    """Read the CSV, fix the header, recode the target (UCI selector 1 -> 1, 2 -> 0)."""
    df = pd.read_csv(path)
    expected = ["age", "gender", "tot_bilirubin", "direct_bilirubin", "tot_proteins", "albumin",
                "ag_ratio", "sgpt", "sgot", "alkphos", "is_patient"]
    if list(df.columns) != expected:
        raise ValueError(f"Unexpected columns {list(df.columns)}; expected the ILPD header {expected}")
    df = df.rename(columns=HEADER_FIX)
    if not set(df["is_patient"].unique()) <= {1, 2}:
        raise ValueError("is_patient must contain only 1 (patient) and 2 (non-patient)")
    df[TARGET] = (df.pop("is_patient") == 1).astype(int)
    df = df[FEATURES_RAW + [TARGET]]
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    return df


def sanity_check(df: pd.DataFrame) -> None:
    """Physiological ranges that only hold if the header fix is right."""
    assert df["tot_proteins"].between(2, 10).all(), "total protein should be ~2–10 g/dL"
    assert df["albumin"].between(0.5, 6).all(), "albumin should be ~0.5–6 g/dL"
    assert df["sgpt"].min() >= 5 and df["sgot"].min() >= 5, "ALT / AST are enzymes in IU/L"
    assert df["alkphos"].min() >= 50, "alkaline phosphatase is in IU/L (tens to thousands)"
