from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data"
KEYS = ["Customer ID", "CustomerMonth"]
RISK_LEVELS = ("High", "Medium", "Low")


def load_scores() -> pd.DataFrame:
    """Load one row per scored customer-month, with summaries for held-out months."""
    scores = pd.read_parquet(DATA_DIR / "risk_scores.parquet")
    summaries = pd.read_parquet(
        DATA_DIR / "risk_summaries.parquet",
        columns=[*KEYS, "risk_level", "risk_summary"],
    )
    purchases = pd.read_parquet(
        DATA_DIR / "features_and_label.parquet",
        columns=[*KEYS, "spend_90d", "order_count_90d"],
    )

    scores = scores.merge(summaries, on=KEYS, how="left", validate="one_to_one")
    scores = scores.merge(purchases, on=KEYS, how="left", validate="one_to_one")

    held_out_summaries = scores.loc[scores["split"].eq("test"), ["risk_summary", "risk_level"]]
    if held_out_summaries.isna().any().any():
        raise ValueError("Some held-out scores are missing their saved risk summaries.")
    if scores[["spend_90d", "order_count_90d"]].isna().any().any():
        raise ValueError("Some scores are missing their saved purchase features.")
    return scores
