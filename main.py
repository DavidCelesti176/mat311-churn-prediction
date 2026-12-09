from argparse import ArgumentParser
from pathlib import Path

from src.data.load_data import load_data
from src.models.compare_models import compare_models
from src.models.train_ensemble import train_ensemble


def main():
    """Run the Kaggle prediction workflow."""
    parser = ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw/customer-churn-prediction5.zip"))
    parser.add_argument("--output", type=Path, default=Path("outputs/churn_regularized_ensemble.csv"))
    parser.add_argument("--compare-only", action="store_true", help="Run the three course models only.")
    args = parser.parse_args()

    print("Loading Kaggle data")
    train, test = load_data(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print("Comparing the baseline, k-NN, and decision tree")
    compare_models(train, args.output.parent)
    if args.compare_only:
        return
    print("Training and validating the ensemble")
    submission = train_ensemble(train, test)
    submission.to_csv(args.output, index=False)
    print(f"Saved {len(submission):,} predictions to {args.output}")


if __name__ == "__main__":
    main()
