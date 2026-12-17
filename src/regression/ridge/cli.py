"""Command line interface: python -m src.regression.ridge <command>."""

from __future__ import annotations

import argparse
import sys
import traceback
from typing import Optional

from .config import ensure_output_dirs, make_paths
from .logging_utils import close_logging, iso_now, setup_logging
from .reporting import run_publish, run_report
from .training import (
    DEFAULT_MODEL,
    DEFAULT_VARIANT,
    VARIANTS,
    run_baseline,
    run_check,
    run_evaluate,
    run_predict,
    run_tune,
)


def _add_common_options(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--data-dir",
        default=None,
        help=(
            "Folder with train_raw_features.csv, test_raw_features.csv, "
            "preprocessor_linear.joblib, preprocessor_linear_pca.joblib and the JSON config files. "
            "Relative paths resolve against the project root."
        ),
    )
    subparser.add_argument(
        "--artifacts-dir",
        default=None,
        help=(
            "Folder for saved pipelines and metadata.json. "
            "Relative paths resolve against the project root."
        ),
    )
    subparser.add_argument(
        "--out-dir",
        default=None,
        help=(
            "Folder for tables, predictions, figures, logs and run_manifest.json. "
            "Relative paths resolve against the project root."
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.regression.ridge",
        description="Ridge ADR regression pipeline for the City Hotel Booking project.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser(
        "check",
        help="Check data, columns and both preprocessor templates; write tables 01 and 02.",
    )
    _add_common_options(check)

    baseline = subparsers.add_parser(
        "baseline",
        help=(
            "Run GroupKFold CV for the baseline Ridge in both variants, "
            "check solver and PCA equivalence, fit on all train rows and save both pipelines."
        ),
    )
    _add_common_options(baseline)

    tune = subparsers.add_parser(
        "tune",
        help=(
            "Run GridSearchCV (GroupKFold) for both variants, save the best pipelines "
            "and write the CV and search tables."
        ),
    )
    _add_common_options(tune)

    evaluate = subparsers.add_parser(
        "evaluate",
        help="Score all 4 saved pipelines once on the test set and write test metrics and predictions.",
    )
    _add_common_options(evaluate)

    predict = subparsers.add_parser(
        "predict",
        help="Predict ADR for example records or a JSON file using a saved pipeline.",
    )
    _add_common_options(predict)
    predict.add_argument(
        "--variant",
        default=DEFAULT_VARIANT,
        choices=list(VARIANTS),
        help=f"Model variant (default '{DEFAULT_VARIANT}').",
    )
    predict.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=["baseline", "tuned"],
        help=f"Saved model type (default '{DEFAULT_MODEL}').",
    )
    group = predict.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--example",
        action="store_true",
        help="Use EXAMPLE_RECORDS from config.py.",
    )
    group.add_argument(
        "--input",
        default=None,
        help="Path to a JSON file with records (one object, a list, or {'records': [...]}).",
    )

    report = subparsers.add_parser(
        "report",
        help=(
            "Regenerate OOF and extended test predictions, tables 10, 11 and 16, "
            "and all 12 figures from saved artifacts and tables."
        ),
    )
    _add_common_options(report)

    publish = subparsers.add_parser(
        "publish",
        help=(
            "Copy tables/*.csv and figures/*.png into docs/regression/ridge/results/ "
            "(prediction files are not copied)."
        ),
    )
    _add_common_options(publish)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        paths = make_paths(
            data_dir=args.data_dir,
            artifacts_dir=args.artifacts_dir,
            out_dir=args.out_dir,
        )
        ensure_output_dirs(paths)
        logger, log_path = setup_logging(args.command, paths.logs_dir)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    try:
        logger.info(f"Command: {args.command}")
        logger.info(f"Project root: {paths.project_root.as_posix()}")
        logger.info(f"Data dir: {paths.data_dir.as_posix()}")
        logger.info(f"Artifacts dir: {paths.artifacts_dir.as_posix()}")
        logger.info(f"Output dir: {paths.out_dir.as_posix()}")
        logger.info(f"Log file: {log_path.as_posix()}")
        logger.info(f"Started: {iso_now()}")

        if args.command == "check":
            run_check(paths, logger)
        elif args.command == "baseline":
            run_baseline(paths, logger)
        elif args.command == "tune":
            run_tune(paths, logger)
        elif args.command == "evaluate":
            run_evaluate(paths, logger)
        elif args.command == "predict":
            run_predict(
                paths,
                example=bool(args.example),
                input_path=args.input,
                variant=args.variant,
                model_name=args.model,
                logger=logger,
            )
        elif args.command == "report":
            run_report(paths, logger)
        elif args.command == "publish":
            run_publish(paths, logger)
        else:
            raise ValueError(f"Unknown command: {args.command}")

        logger.info("Done.")
        return 0
    except Exception as exc:
        logger.error(f"ERROR: {type(exc).__name__}: {exc}")
        logger.error(traceback.format_exc())
        return 1
    finally:
        close_logging(logger)