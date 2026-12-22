"""Load, clean and prepare the product recommendation data.
"""
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "content_based_recommendation_dataset.csv"

TARGET = "Probability for the product to be recommended to the person"
PRICE = "Price of the product"
MEDIAN_PRICE = "Median purchasing price (in rupees)"
CLICKS = "Number of clicks on similar products"
PURCHASES = "Number of similar products purchased so far"
CATEGORICAL = ["Gender", "Brand of the product", "Holiday", "Season",
               "Geographical locations", "Price band"]


def load_data(path=DATA_PATH):
    """Read the CSV file and remove exact duplicate rows."""
    return pd.read_csv(path).drop_duplicates().reset_index(drop=True)


def prepare_features(df):
    """Create the engineered features and one-hot encode the categories."""
    df = df.copy()

    # Log transform reduces the skew in the two price columns
    df["Log price"] = np.log1p(df[PRICE])
    df["Log median purchasing price"] = np.log1p(df[MEDIAN_PRICE])
    df = df.drop(columns=[PRICE, MEDIAN_PRICE])

    # Purchases relative to clicks (+1 avoids dividing by zero)
    df["Purchase conversion rate"] = df[PURCHASES] / (df[CLICKS] + 1)

    # Group prices into four bands
    df["Price band"] = pd.cut(df["Log price"], bins=4,
                              labels=["Low", "Medium", "High", "Premium"])

    df = pd.get_dummies(df, columns=CATEGORICAL, drop_first=True, dtype=int)
    return df.drop(columns=TARGET), df[TARGET]


def select_features(x_train, y_train, min_correlation=0.2):
    """Keep features whose absolute correlation with the target is high enough."""
    # A brand missing from the training rows has no correlation, so it counts as 0
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = x_train.corrwith(y_train).abs().fillna(0)
    correlation = correlation.sort_values(ascending=False)
    return correlation[correlation >= min_correlation].index.tolist()
