import pandas as pd

NUMERIC_COLUMNS = [
    "Age", "Tenure", "Usage Frequency", "Support Calls", "Total Spend", "Last Interaction"
]
CATEGORY_COLUMNS = ["Gender", "Subscription Type", "Contract Length"]

def build_features(customers):
    """Convert numeric fields and one-hot encode subscription categories."""
    numeric = customers[NUMERIC_COLUMNS].copy()
    numeric["Support Calls"] = numeric["Support Calls"].replace("none", "0")
    numeric = numeric.apply(pd.to_numeric, errors="coerce")
    categories = pd.get_dummies(customers[CATEGORY_COLUMNS], dummy_na=True, dtype=int)
    return pd.concat([numeric, categories], axis=1)
