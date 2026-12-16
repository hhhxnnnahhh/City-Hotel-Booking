"""Data loading, template metadata, feature inventory and inference input preparation."""

from __future__ import annotations

import logging
import math
import warnings
from datetime import date
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import (
    ALLOWED_ARRIVAL_YEAR_MAX,
    ALLOWED_ARRIVAL_YEAR_MIN,
    CAT,
    FEATURE_SPECS,
    GROUP_COLUMN,
    MODEL_FEATURES,
    N_SPLITS,
    STRING_COLUMNS,
    TARGET_COLUMN,
    TEMPLATE_SKLEARN_VERSION,
    VARIANTS,
    RidgePaths,
)
from .logging_utils import get_logger, read_json

MONTHS: dict[str, int] = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}

WEEKDAYS: dict[str, int] = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        missing = pd.isna(value)
    except Exception:
        return False
    if isinstance(missing, (bool, np.bool_)):
        return bool(missing)
    return False


def read_raw_csv(path: Path) -> pd.DataFrame:
    """Read a feature CSV safely: 'None' stays a string and the 10 categorical columns are strings."""
    dtype_map = {column: str for column in CAT}
    return pd.read_csv(path, keep_default_na=False, na_values=[""], dtype=dtype_map)


def load_train_raw(paths: RidgePaths) -> pd.DataFrame:
    df = read_raw_csv(paths.train_path)
    required = list(MODEL_FEATURES) + [TARGET_COLUMN, GROUP_COLUMN]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Train file {paths.train_path} is missing columns: {missing}")
    return df


def load_test_raw(paths: RidgePaths) -> pd.DataFrame:
    """Read the test file (including ADR). Call this only from evaluate (and later report)."""
    df = read_raw_csv(paths.test_path)
    required = list(MODEL_FEATURES) + [TARGET_COLUMN]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Test file {paths.test_path} is missing columns: {missing}")
    return df


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df.loc[:, list(MODEL_FEATURES)].copy()
    y = df.loc[:, TARGET_COLUMN].astype(float).copy()
    return X, y


def make_group_kfold(n_splits: int = N_SPLITS) -> GroupKFold:
    if n_splits < 2:
        raise ValueError("GroupKFold needs at least 2 splits.")
    return GroupKFold(n_splits=n_splits)


def load_preprocessing_config(paths: RidgePaths) -> dict[str, Any]:
    config = read_json(paths.preprocessing_config_path, default=None)
    return config if isinstance(config, dict) else {}


def load_pca_config(paths: RidgePaths) -> dict[str, Any]:
    config = read_json(paths.pca_preprocessing_config_path, default=None)
    return config if isinstance(config, dict) else {}


def load_preprocessor_template(
    paths: RidgePaths,
    variant: str,
    logger: Optional[logging.Logger] = None,
) -> ColumnTransformer:
    """Load the pickled ColumnTransformer template for a variant. Warn (never fail) on version mismatch."""
    path = paths.template_path(variant)
    if not path.is_file():
        raise FileNotFoundError(f"Preprocessor template not found: {path}")
    active_logger = logger or get_logger()
    current_version = sklearn.__version__
    if current_version != TEMPLATE_SKLEARN_VERSION:
        active_logger.warning(
            f"Preprocessor template {path.name} was pickled with scikit-learn "
            f"{TEMPLATE_SKLEARN_VERSION}; this environment has {current_version}. "
            "Loading continues, but results may differ."
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        template = joblib.load(path)
    for item in caught:
        active_logger.warning(f"Warning while loading {path.name}: {item.category.__name__}: {item.message}")
    if not isinstance(template, ColumnTransformer):
        raise TypeError(
            f"Expected a sklearn ColumnTransformer in {path}, got {type(template).__name__}."
        )
    return template


def get_preprocessor_feature_columns(preprocessor: ColumnTransformer) -> list[str]:
    """Read input column names from the ColumnTransformer 'transformers' specification."""
    columns: list[str] = []
    for _, _, spec_columns in preprocessor.transformers:
        if spec_columns is None:
            continue
        if isinstance(spec_columns, str):
            columns.append(spec_columns)
        else:
            for col in spec_columns:
                if isinstance(col, str):
                    columns.append(col)
    seen: set[str] = set()
    ordered: list[str] = []
    for column in columns:
        if column not in seen:
            seen.add(column)
            ordered.append(column)
    if not ordered and hasattr(preprocessor, "feature_names_in_"):
        ordered = [str(name) for name in preprocessor.feature_names_in_]
    return ordered


def _transformer_text(transformer: Any) -> str:
    if transformer is None or transformer == "passthrough":
        return "passthrough"
    if isinstance(transformer, str):
        return transformer
    if isinstance(transformer, OneHotEncoder):
        params = transformer.get_params()
        sparse = params.get("sparse_output", params.get("sparse"))
        return (
            f"OneHotEncoder(drop={params.get('drop')!r}, "
            f"min_frequency={params.get('min_frequency')!r}, "
            f"handle_unknown={params.get('handle_unknown')!r}, "
            f"sparse_output={sparse!r})"
        )
    return type(transformer).__name__


def _encoding_map(transformer: Any, columns: list[str]) -> dict[str, str]:
    """Map input column name -> short encoding text for one branch or transformer."""
    if isinstance(transformer, ColumnTransformer):
        mapping: dict[str, str] = {}
        for _, sub_transformer, spec_columns in transformer.transformers:
            if spec_columns is None:
                continue
            cols = [spec_columns] if isinstance(spec_columns, str) else [c for c in spec_columns if isinstance(c, str)]
            mapping.update(_encoding_map(sub_transformer, cols))
        return mapping
    if isinstance(transformer, Pipeline):
        steps = list(transformer.steps)
        step_names = [name for name, _ in steps]
        if len(steps) >= 2 and step_names[-1] == "pca":
            pca = steps[-1][1]
            previous = [step for _, step in steps[:-1]]
            if len(previous) == 1:
                base = _encoding_map(previous[0], columns)
            else:
                base = {col: " -> ".join(type(step).__name__ for step in previous) for col in columns}
            retained = getattr(pca, "n_components_", None)
            if retained is None:
                retained = getattr(pca, "n_components", None)
            return {
                col: f"{base.get(col, 'scaled numeric')} -> PCA(retained_components={retained!r})"
                for col in columns
            }
        if step_names == ["log", "scale"]:
            return {col: "log1p -> StandardScaler" for col in columns}
        if len(steps) == 1:
            return _encoding_map(steps[0][1], columns)
        text = " -> ".join(type(step).__name__ for _, step in steps)
        return {col: text for col in columns}
    text = _transformer_text(transformer)
    return {col: text for col in columns}


def describe_preprocessor_encoding(preprocessor: ColumnTransformer) -> dict[str, str]:
    descriptions: dict[str, str] = {}
    for _, transformer, spec_columns in preprocessor.transformers:
        if spec_columns is None:
            continue
        cols = [spec_columns] if isinstance(spec_columns, str) else [c for c in spec_columns if isinstance(c, str)]
        descriptions.update(_encoding_map(transformer, cols))
    return descriptions


def build_feature_inventory(templates: dict[str, ColumnTransformer]) -> pd.DataFrame:
    encodings = {variant: describe_preprocessor_encoding(templates[variant]) for variant in VARIANTS}
    rows: list[dict[str, str]] = []
    for spec in FEATURE_SPECS:
        feature = spec["feature"]
        rows.append({
            "feature": feature,
            "type": spec["type"],
            "encoding_linear": encodings["linear"].get(feature, "not found in template"),
            "encoding_linear_pca": encodings["linear_pca"].get(feature, "not found in template"),
            "role": "model input",
            "why_known_at_booking_creation": spec["note"],
        })
    rows.append({
        "feature": TARGET_COLUMN,
        "type": "numeric",
        "encoding_linear": "target (not a model input)",
        "encoding_linear_pca": "target (not a model input)",
        "role": "target",
        "why_known_at_booking_creation": "Average Daily Rate; the value to predict, known only after the stay.",
    })
    rows.append({
        "feature": GROUP_COLUMN,
        "type": "integer",
        "encoding_linear": "CV group only (not a model input)",
        "encoding_linear_pca": "CV group only (not a model input)",
        "role": "CV group",
        "why_known_at_booking_creation": "Identifier of identical-row sets; used only for GroupKFold and never given to the model.",
    })
    return pd.DataFrame(rows, columns=[
        "feature", "type", "encoding_linear", "encoding_linear_pca", "role", "why_known_at_booking_creation",
    ])


def normalize_arrival_month(value: Any) -> str:
    """Return the arrival month as a digit string '1'..'12'. Accepts a number or a month name."""
    if _is_missing(value) or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Invalid arrival_month value {value!r}.")
    if isinstance(value, (int, np.integer)):
        number = int(value)
        if 1 <= number <= 12:
            return str(number)
        raise ValueError(f"arrival_month must be 1-12, got {value!r}.")
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if number.is_integer() and 1 <= int(number) <= 12:
            return str(int(number))
        raise ValueError(f"arrival_month must be 1-12, got {value!r}.")
    text = str(value).strip()
    lowered = text.lower()
    if lowered in MONTHS:
        return str(MONTHS[lowered])
    if text.isdigit():
        number = int(text)
        if 1 <= number <= 12:
            return str(number)
    raise ValueError(f"Unknown arrival_month value {value!r}. Use a month name such as 'July' or a number 1-12.")


def normalize_arrival_dow(value: Any) -> str:
    """Return the weekday as a digit string '0' (Monday) .. '6' (Sunday)."""
    if _is_missing(value) or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Invalid arrival_dow value {value!r}.")
    if isinstance(value, (int, np.integer)):
        number = int(value)
        if 0 <= number <= 6:
            return str(number)
        raise ValueError(f"arrival_dow must be 0-6 (Monday=0), got {value!r}.")
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if number.is_integer() and 0 <= int(number) <= 6:
            return str(int(number))
        raise ValueError(f"arrival_dow must be 0-6 (Monday=0), got {value!r}.")
    text = str(value).strip()
    lowered = text.lower()
    if lowered in WEEKDAYS:
        return str(WEEKDAYS[lowered])
    if text.isdigit():
        number = int(text)
        if 0 <= number <= 6:
            return str(number)
    raise ValueError(f"Unknown arrival_dow value {value!r}. Use a weekday name such as 'Friday' or a number 0-6.")


def normalize_agent_value(value: Any) -> str:
    """Return the Agent category as a string; strip a trailing '.0'; missing becomes 'None'."""
    if _is_missing(value):
        return "None"
    if isinstance(value, (bool, np.bool_)):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isnan(number):
            return "None"
        if number.is_integer():
            return str(int(number))
        return str(number)
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none"}:
        return "None"
    if text.endswith(".0") and text[:-2].lstrip("-").isdigit():
        return text[:-2]
    return text


def _field(record: dict[str, Any], name: str, position: int, required: bool = True, default: Any = None) -> Any:
    if name in record and not _is_missing(record[name]):
        return record[name]
    if not required:
        return default
    raise ValueError(f"Record {position}: missing required field '{name}'.")


def _required_text(record: dict[str, Any], field: str, position: int) -> str:
    value = _field(record, field, position)
    text = str(value).strip()
    if text == "":
        raise ValueError(f"Record {position}: field '{field}' must not be empty.")
    return text


def _coerce_number(value: Any, field: str, position: int) -> float:
    if _is_missing(value):
        raise ValueError(f"Record {position}: field '{field}' is missing.")
    if isinstance(value, (bool, np.bool_)):
        return float(int(bool(value)))
    try:
        number = float(value.strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Record {position}: field '{field}' must be numeric, got {value!r}.") from None
    if math.isnan(number) or math.isinf(number):
        raise ValueError(f"Record {position}: field '{field}' must be a finite number, got {value!r}.")
    return number


def _coerce_int(value: Any, field: str, position: int) -> int:
    number = _coerce_number(value, field, position)
    if number != int(number):
        raise ValueError(f"Record {position}: field '{field}' must be an integer, got {value!r}.")
    return int(number)


def prepare_inputs(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Turn records (19 model columns or source labels) into a DataFrame ready for the pipeline."""
    if not isinstance(records, (list, tuple)) or len(records) == 0:
        raise ValueError("records must be a non-empty list of dictionaries.")
    rows: list[dict[str, Any]] = []
    for position, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"Record {position}: expected a JSON object (dictionary).")

        year = _coerce_int(_field(record, "ArrivalDateYear", position), "ArrivalDateYear", position)
        if year < ALLOWED_ARRIVAL_YEAR_MIN or year > ALLOWED_ARRIVAL_YEAR_MAX:
            raise ValueError(
                f"Record {position}: ArrivalDateYear={year} is outside the allowed range "
                f"{ALLOWED_ARRIVAL_YEAR_MIN}-{ALLOWED_ARRIVAL_YEAR_MAX}."
            )

        if "arrival_month" in record and not _is_missing(record["arrival_month"]):
            month_text = normalize_arrival_month(record["arrival_month"])
        else:
            month_text = normalize_arrival_month(_field(record, "ArrivalDateMonth", position))
        month_number = int(month_text)

        if "arrival_dow" in record and not _is_missing(record["arrival_dow"]):
            dow_text = normalize_arrival_dow(record["arrival_dow"])
        else:
            day = _coerce_int(_field(record, "ArrivalDateDayOfMonth", position), "ArrivalDateDayOfMonth", position)
            try:
                arrival_date = date(year, month_number, day)
            except ValueError as exc:
                raise ValueError(
                    f"Record {position}: invalid arrival date (year={year}, month={month_number}, day={day}): {exc}"
                ) from None
            dow_text = str(arrival_date.weekday())

        lead_time = _coerce_int(_field(record, "LeadTime", position), "LeadTime", position)

        if "total_nights" in record and not _is_missing(record["total_nights"]):
            total_nights = _coerce_int(record["total_nights"], "total_nights", position)
        else:
            weekend = _coerce_int(_field(record, "StaysInWeekendNights", position), "StaysInWeekendNights", position)
            week = _coerce_int(_field(record, "StaysInWeekNights", position), "StaysInWeekNights", position)
            total_nights = weekend + week

        adults = _coerce_int(_field(record, "Adults", position), "Adults", position)
        children_raw = record.get("Children", 0)
        children = 0 if _is_missing(children_raw) else _coerce_int(children_raw, "Children", position)
        babies_raw = record.get("Babies", 0)
        babies = 0 if _is_missing(babies_raw) else _coerce_int(babies_raw, "Babies", position)
        is_repeated_guest = _coerce_int(_field(record, "IsRepeatedGuest", position), "IsRepeatedGuest", position)

        if "has_previous_cancellations" in record and not _is_missing(record["has_previous_cancellations"]):
            has_previous = _coerce_int(record["has_previous_cancellations"], "has_previous_cancellations", position)
        else:
            previous = _coerce_number(
                _field(record, "PreviousCancellations", position), "PreviousCancellations", position
            )
            has_previous = 1 if previous > 0 else 0

        if "has_company" in record and not _is_missing(record["has_company"]):
            has_company = _coerce_int(record["has_company"], "has_company", position)
        else:
            company_raw = record.get("Company", "None")
            company_text = "None" if _is_missing(company_raw) else str(company_raw).strip()
            if company_text == "" or company_text.lower() in {"none", "nan"}:
                company_text = "None"
            has_company = 0 if company_text == "None" else 1

        meal = _required_text(record, "Meal", position)
        country_raw = record.get("Country")
        if _is_missing(country_raw):
            country = "Unknown"
        else:
            country_text = str(country_raw).strip()
            country = "Unknown" if country_text == "" or country_text.lower() == "nan" else country_text
        market_segment = _required_text(record, "MarketSegment", position)
        distribution_channel = _required_text(record, "DistributionChannel", position)
        reserved_room_type = _required_text(record, "ReservedRoomType", position)
        deposit_type = _required_text(record, "DepositType", position)
        customer_type = _required_text(record, "CustomerType", position)
        agent = normalize_agent_value(record.get("Agent"))

        rows.append({
            "LeadTime": lead_time,
            "total_nights": total_nights,
            "Adults": adults,
            "Children": children,
            "Babies": babies,
            "ArrivalDateYear": year,
            "IsRepeatedGuest": is_repeated_guest,
            "has_previous_cancellations": has_previous,
            "has_company": has_company,
            "arrival_month": month_text,
            "arrival_dow": dow_text,
            "Meal": meal,
            "Country": country,
            "MarketSegment": market_segment,
            "DistributionChannel": distribution_channel,
            "ReservedRoomType": reserved_room_type,
            "DepositType": deposit_type,
            "CustomerType": customer_type,
            "Agent": agent,
        })
    df = pd.DataFrame(rows, columns=list(MODEL_FEATURES))
    for column in STRING_COLUMNS:
        df[column] = df[column].astype(object)
    return df