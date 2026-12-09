"""Feature engineering shared by the notebook, the prediction script and the tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

SKEWED = ["tot_bilirubin", "direct_bilirubin", "alkphos", "sgpt", "sgot"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return model features: log of skewed lab values + two clinical ratios + is_male."""
    out = pd.DataFrame(index=df.index)
    out["age"] = df["age"]
    out["is_male"] = (df["gender"].astype(str).str.lower() == "male").astype(int)
    for col in SKEWED:
        out[f"log_{col}"] = np.log1p(df[col])
    # indirect (unconjugated) bilirubin = total − direct
    out["indirect_bilirubin"] = (df["tot_bilirubin"] - df["direct_bilirubin"]).clip(lower=0)
    # De Ritis ratio AST / ALT
    out["ast_alt_ratio"] = df["sgot"] / df["sgpt"]
    out["tot_proteins"] = df["tot_proteins"]
    out["albumin"] = df["albumin"]
    out["ag_ratio"] = df["ag_ratio"]          # 4 missing values -> imputed inside the model pipeline
    return out
