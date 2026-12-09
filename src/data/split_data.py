from sklearn.model_selection import train_test_split

def split_data(train):
    """Create the shared, reproducible 70/30 training and validation split."""
    fit, validation = train_test_split(
        train, test_size=0.30, stratify=train["Churn"], random_state=123
    )
    return fit.reset_index(drop=True), validation.reset_index(drop=True)
