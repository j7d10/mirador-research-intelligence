
import pandas as pd
import re

REQUIRED = {"satisfaction", "feedback"}

def process_csv(file):
    df = pd.read_csv(file)

    # Normalize column names
    df.columns = [
        re.sub(r"[^a-z0-9_]", "_", c.strip().lower())
        for c in df.columns
    ]

    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {', '.join(sorted(missing))}"
        )

    # Clean data
    df = df.drop_duplicates()
    df["feedback"] = df["feedback"].fillna("").astype(str).str.strip()

    df["satisfaction"] = pd.to_numeric(
        df["satisfaction"], errors="coerce"
    )
    df = df.dropna(subset=["satisfaction"])
    df = df[df["satisfaction"].between(1, 5)]

    if df.empty:
        raise ValueError("No valid survey responses remain.")

    # Basic automatic analysis
    analysis = {
        "total_records": int(len(df)),
        "average_satisfaction": round(
            float(df["satisfaction"].mean()), 2
        ),
        "positive": int((df["satisfaction"] >= 4).sum()),
        "neutral": int((df["satisfaction"] == 3).sum()),
        "negative": int((df["satisfaction"] <= 2).sum()),
        "feedback_records": int((df["feedback"] != "").sum()),
    }

    return df, analysis
