"""Build the tidy dataset and print its shape, date range and feature count.

Run from the project root:
    .venv/bin/python scripts/build_dataset.py
Add --refresh to force a fresh download instead of using the cached files.
"""

import argparse
import os
import sys

# Make sure the project root is importable when running this file directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import build_dataset
from src.features import build_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--refresh", action="store_true", help="re-download raw data instead of using cache"
    )
    args = parser.parse_args()

    df = build_dataset(refresh=args.refresh)
    print("Dataset shape:", df.shape)
    print("Date range:", df.index.min().date(), "to", df.index.max().date())

    X, _ = build_features(df)
    print("Usable modeling rows:", len(X))
    print("Feature columns:", list(X.columns))


if __name__ == "__main__":
    main()
