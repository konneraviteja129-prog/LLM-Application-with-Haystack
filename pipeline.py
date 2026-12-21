from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["question_words", "answer_words", "answer_question_ratio"]


def clean(df):
    df = df.copy()
    df = df.loc[:, df.isnull().mean() <= 0.4]
    for col in df.columns:
        numeric = pd.api.types.is_numeric_dtype(df[col])
        df[col] = df[col].fillna(df[col].median() if numeric else "Unknown")
    assert df.isnull().sum().sum() == 0
    return df


def engineer(df):
    df = df.copy()
    df["question_words"] = df["question"].str.split().str.len()
    df["answer_words"] = df["answer"].str.split().str.len()
    df["answer_question_ratio"] = df["answer_words"] / df["question_words"].clip(lower=1)
    return df


def preprocess(df):
    """Clean an FAQ DataFrame (or CSV path), add features and scale them.
    Returns X (scaled numeric features) and y (answer text).
    Saves the fitted scaler to models/scaler.pkl."""
    if not isinstance(df, pd.DataFrame):
        df = pd.read_csv(df)
    df = engineer(clean(df))
    scaler = StandardScaler()
    X = pd.DataFrame(scaler.fit_transform(df[FEATURES]), columns=FEATURES, index=df.index)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(scaler, ROOT / "models" / "scaler.pkl")
    return X, df["answer"]


if __name__ == "__main__":
    path = ROOT / "data" / "cleaned_dataset.csv"
    X, y = preprocess(path)
    print("X:", X.shape, "y:", y.shape)
    print(X.head())
