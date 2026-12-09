from zipfile import ZipFile

import pandas as pd


def load_data(path):
    """Load labeled training rows and unlabeled Kaggle test rows."""
    with ZipFile(path) as archive:
        return pd.read_csv(archive.open("train.csv")), pd.read_csv(archive.open("test.csv"))
