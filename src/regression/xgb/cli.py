"""Command line interface: python -m src.regression.xgb <command>."""

from __future__ import annotations

import argparse
import sys
import traceback
from typing import Optional

from .config import N_ITER_DEFAULT, ensure_output_dirs, make_paths
from .logging_utils import close_logging, iso_now, setup_logging
from .reporting import run_all, run_publish, run_report
from .training import run_baseline, run_check, run_evaluate, run_predict, run_tune


def _add_common_options(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--data-dir",
        default=None,
        help="Folder with train_raw_features.csv, test_raw_features.csv and preprocessor_tree.joblib. "
             "Relative paths resolve against the project root.",
    )
    subparser.add_argument(
        "--artifacts-dir",
        default=None,
        help="Folder for saved pipelines and metadata.json. Relative paths resolve against the project root.",
    )
    subparser.add_argument(
        "--out-dir",
        default=None,
        help="Folder for tables, predictions, figures, logs and run_manifest.json. "
             "Relative paths resolve against the project root.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.regression.xgb",
        description="XGBoost ADR regression pipeline for the City Hotel Booking project.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check", help="Check data, columns and preprocessor; write tables 01 and 02.")
    _add_common_options(check)

    baseline = subparsers.add_parser(
        "baseline",
        help="Run GroupKFold CV for the baseline XGBRegressor, fit it on all train rows and save it.",
    )
    _add_common_options(baseline)

    tune = subparsers.add_parser(
        "tune",
        help="Run RandomizedSearchCV (GroupKFold), save the best pipeline and the CV tables.",
    )
    _add_common_options(tune)
    tune.add_argument(
        "--n-iter",
        type=int,
        default=N_ITER_DEFAULT,
        help=f"Number of sampled configurations (default {N_ITER_DEFAULT}).",
    )
    tune.add_argument(
        "--overwrite",
        action="store_true",
        help="For a non-default --n-iter smoke test, write into the normal artifacts/out folders "
             "instead of the smoke_n<N> folders.",
    )

    evaluate = subparsers.add_parser(
        "evaluate",
        help="Score the baseline (refit on full train) and the tuned pipeline once on the test set.",
    )
    _add_common_options(evaluate)

    predict = subparsers.add_parser(
        "predict",
        help="Predict ADR for example records or a JSON file using the saved pipeline.",
    )
    _add_common_options(predict)
    group = predict.add_mutually_exclusive_group(required=True)
    group.add_argument("--example", action="store_true", help="Use EXAMPLE_RECORDS from config.py.")
    group.add_argument(
        "--input",
        default=None,
        help="Path to a JSON file with records (one object, a list, or {'records': [...]}).",
    )

    report = subparsers.add_parser(
        "report",
        help="Regenerate OOF/test predictions, error-by-slice and importance tables, and figures from saved artifacts.",
    )
    _add_common_options(report)
    report.add_argument(
        "--allow-partial-search",
        action="store_true",
        help="Continue even when metadata records a partial search (n_iter below the default). Diagnostic only.",
    )

    publish = subparsers.add_parser(
        "publish",
        help="Copy tables/*.csv and figures/*.png (not predictions) into docs/regression/xgboost/results/.",
    )
    _add_common_options(publish)
    publish.add_argument(
        "--allow-partial-search",
        action="store_true",
        help="Continue even when metadata records a partial search (n_iter below the default). Diagnostic only.",
    )

    all_command = subparsers.add_parser(
        "all",
        help="Run check, baseline, tune, evaluate, report and publish in this order.",
    )
    _add_common_options(all_command)
    all_command.add_argument(
        "--n-iter",
        type=int,
        default=N_ITER_DEFAULT,
        help=f"Number of sampled configurations for tune (default {N_ITER_DEFAULT}; must be the default).",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        paths = make_paths(data_dir=args.data_dir, artifacts_dir=args.artifacts_dir, out_dir=args.out_dir)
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
            run_tune(paths, n_iter=args.n_iter, overwrite=bool(args.overwrite), logger=logger)
        elif args.command == "evaluate":
            run_evaluate(paths, logger)
        elif args.command == "predict":
            run_predict(paths, example=bool(args.example), input_path=args.input, logger=logger)
        elif args.command == "report":
            run_report(paths, logger=logger, allow_partial_search=bool(args.allow_partial_search))
        elif args.command == "publish":
            run_publish(paths, logger=logger, allow_partial_search=bool(args.allow_partial_search))
        elif args.command == "all":
            run_all(paths, n_iter=args.n_iter, logger=logger)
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