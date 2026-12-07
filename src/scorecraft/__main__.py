"""Command line entry point: ``python -m scorecraft <command>``."""

import argparse

from scorecraft import data


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="scorecraft")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="download the Kaggle data into data/raw")
    sub.add_parser("parquet", help="convert data/raw CSV files to Parquet")
    args = parser.parse_args(argv)

    if args.command == "download":
        data.download()
        missing = data.missing_raw_files(data.DATA_RAW)
        print("All files present." if not missing else f"Missing: {missing}")
    elif args.command == "parquet":
        for table, n in data.to_parquet().items():
            print(f"{table:>24}: {n:>10,} rows")


if __name__ == "__main__":
    main()
