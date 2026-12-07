"""Command line entry point: ``python -m scorecraft <command>``."""

import argparse

import pandas as pd

from scorecraft import data
from scorecraft.features import build_features
from scorecraft.paths import DATA_PARQUET, DATA_PROCESSED
from scorecraft.split import make_split


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="scorecraft")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="download the Kaggle data into data/raw")
    sub.add_parser("parquet", help="convert data/raw CSV files to Parquet")
    sub.add_parser("features", help="build data/processed/features.parquet")
    sub.add_parser("split", help="write data/processed/split.parquet")
    args = parser.parse_args(argv)

    if args.command == "download":
        data.download()
        missing = data.missing_raw_files(data.DATA_RAW)
        print("All files present." if not missing else f"Missing: {missing}")
    elif args.command == "parquet":
        for table, n in data.to_parquet().items():
            print(f"{table:>24}: {n:>10,} rows")
    elif args.command == "features":
        features, protected = build_features(DATA_PARQUET)
        DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
        features.to_parquet(DATA_PROCESSED / "features.parquet", index=False)
        protected.to_parquet(DATA_PROCESSED / "protected.parquet", index=False)
        train = features[features["IS_TRAIN"] == 1]
        print(f"features: {features.shape[0]:,} rows x {features.shape[1]} columns")
        print(f"train rows: {len(train):,}, default rate: {train['TARGET'].mean():.4f}")
    elif args.command == "split":
        features = pd.read_parquet(DATA_PROCESSED / "features.parquet")
        split = make_split(features)
        split.to_parquet(DATA_PROCESSED / "split.parquet", index=False)
        print(split["SPLIT"].value_counts().to_string())


if __name__ == "__main__":
    main()
