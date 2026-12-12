"""Command line entry point: ``python -m scorecraft <command>``."""

import argparse

import pandas as pd

from scorecraft import data
from scorecraft.dataset import load_kaggle_test, load_splits
from scorecraft.features import build_features
from scorecraft.paths import DATA_PARQUET, DATA_PROCESSED, MODELS_DIR, REPORTS_DIR
from scorecraft.split import make_split


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="scorecraft")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="download the Kaggle data into data/raw")
    sub.add_parser("parquet", help="convert data/raw CSV files to Parquet")
    sub.add_parser("features", help="build data/processed/features.parquet")
    sub.add_parser("split", help="write data/processed/split.parquet")
    tr = sub.add_parser("train", help="train both models, evaluate, write reports/")
    tr.add_argument("--trials", type=int, default=30, help="Optuna trials for LightGBM")
    tr.add_argument("--margin", type=float, default=0.15, help="interest margin of a good loan")
    dc = sub.add_parser("demo-card", help="publishable demo scorecard -> models/")
    dc.add_argument("--n", type=int, default=50_000, help="number of synthetic applicants")
    sub.add_parser("submit", help="Kaggle submission from the LightGBM model")
    al = sub.add_parser(
        "all", help="end to end: download -> parquet -> features -> split -> train -> demo-card"
    )
    al.add_argument("--trials", type=int, default=30, help="Optuna trials for LightGBM")
    al.add_argument("--margin", type=float, default=0.15, help="interest margin of a good loan")
    al.add_argument("--n", type=int, default=50_000, help="number of synthetic applicants")
    args = parser.parse_args(argv)

    if args.command == "all":
        steps = [
            ["parquet"],
            ["features"],
            ["split"],
            ["train", "--trials", str(args.trials), "--margin", str(args.margin)],
            ["demo-card", "--n", str(args.n)],
        ]
        if data.missing_raw_files(data.DATA_RAW):
            steps.insert(0, ["download"])
        else:
            print("== download: raw files already present, skipped")
        for step in steps:
            print(f"== {step[0]}")
            main(step)
        return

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
    elif args.command == "train":
        from scorecraft import pipeline, report

        protected = pd.read_parquet(DATA_PROCESSED / "protected.parquet")
        results = pipeline.run(load_splits(), protected, n_trials=args.trials, margin=args.margin)
        md = report.write(results)
        for name, m in results["models"].items():
            t = m["test"]
            print(
                f"{name:>10}: test Gini {t['gini']:.4f}  KS {t['ks']:.4f}  PSI {t['psi']:.4f}"
                f"  cut-off {m['cutoff']:.2f}"
            )
        print(f"report: {md}")
    elif args.command == "demo-card":
        from scorecraft.demo import build_demo_card, write_demo_card

        card, summary = build_demo_card(load_splits(), n_synthetic=args.n)
        path, md = write_demo_card(card, summary, MODELS_DIR, REPORTS_DIR)
        print(
            f"teacher Gini (real test) {summary['teacher_gini_test']:.4f}  "
            f"demo card Gini (real test) {summary['demo_gini_test']:.4f}  "
            f"cut-off {summary['cutoff_pd']:.2f}"
        )
        print(f"card: {path}\nreport: {md}")
    elif args.command == "submit":
        import joblib

        from scorecraft.gbm import predict_pd

        model = joblib.load(DATA_PROCESSED / "models" / "lightgbm.joblib")
        X, ids = load_kaggle_test()
        out = DATA_PROCESSED / "submission.csv"
        pd.DataFrame({"SK_ID_CURR": ids, "TARGET": predict_pd(model, X)}).to_csv(out, index=False)
        print(f"{len(ids):,} rows -> {out}")


if __name__ == "__main__":
    main()
