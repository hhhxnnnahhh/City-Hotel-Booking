"""Tests for loading, feature handling and inference input preparation."""

from __future__ import annotations

import inspect

import pandas as pd
import pytest

from src.regression.ridge.config import (
    ALLOWED_ARRIVAL_YEAR_MAX,
    ALLOWED_ARRIVAL_YEAR_MIN,
    GROUP_COLUMN,
    MODEL_FEATURES,
    TARGET_COLUMN,
)
from src.regression.ridge.data import (
    build_feature_inventory,
    get_preprocessor_feature_columns,
    load_preprocessor_template,
    normalize_agent_value,
    normalize_arrival_dow,
    normalize_arrival_month,
    prepare_inputs,
    read_raw_csv,
    split_features_target,
)

STRING_COLUMNS = (
    "arrival_month",
    "arrival_dow",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "DepositType",
    "CustomerType",
    "Agent",
)


def _source_record() -> dict:
    return {
        "LeadTime": 35,
        "StaysInWeekendNights": 1,
        "StaysInWeekNights": 4,
        "Adults": 2,
        "Children": 0,
        "Babies": 0,
        "ArrivalDateYear": 2016,
        "ArrivalDateMonth": "July",
        "ArrivalDateDayOfMonth": 15,
        "IsRepeatedGuest": 0,
        "PreviousCancellations": 0,
        "Company": "None",
        "Meal": "BB",
        "Country": "PRT",
        "MarketSegment": "Online TA",
        "DistributionChannel": "TA/TO",
        "ReservedRoomType": "A",
        "DepositType": "No Deposit",
        "CustomerType": "Transient",
        "Agent": "240.0",
    }


def _model_record() -> dict:
    return {
        "LeadTime": 35,
        "total_nights": 5,
        "Adults": 2,
        "Children": 0,
        "Babies": 0,
        "ArrivalDateYear": 2016,
        "IsRepeatedGuest": 0,
        "has_previous_cancellations": 0,
        "has_company": 0,
        "arrival_month": "7",
        "arrival_dow": "4",
        "Meal": "BB",
        "Country": "PRT",
        "MarketSegment": "Online TA",
        "DistributionChannel": "TA/TO",
        "ReservedRoomType": "A",
        "DepositType": "No Deposit",
        "CustomerType": "Transient",
        "Agent": "240",
    }


def _inventory(default_paths):
    templates = {
        "linear": load_preprocessor_template(default_paths, "linear"),
        "linear_pca": load_preprocessor_template(default_paths, "linear_pca"),
    }
    parameters = list(inspect.signature(build_feature_inventory).parameters)
    if len(parameters) >= 2:
        return build_feature_inventory(templates["linear"], templates["linear_pca"])
    return build_feature_inventory(templates)


def test_loader_dtypes(default_paths):
    df = read_raw_csv(default_paths.train_path)
    for column in STRING_COLUMNS:
        assert column in df.columns
        assert not pd.api.types.is_numeric_dtype(df[column])
        assert df[column].map(lambda value: isinstance(value, str)).all()
        assert not df[column].isna().any()
    assert set(df["arrival_month"].unique()).issubset({str(i) for i in range(1, 13)})
    assert set(df["arrival_dow"].unique()).issubset({str(i) for i in range(7)})


def test_feature_list_excludes_target_and_group(train_sample):
    X, y = split_features_target(train_sample)
    assert list(X.columns) == list(MODEL_FEATURES)
    assert TARGET_COLUMN not in X.columns
    assert GROUP_COLUMN not in X.columns
    assert len(y) == len(train_sample)
    assert y.notna().all()


def test_preprocessor_columns_for_both_variants(default_paths):
    for variant in ("linear", "linear_pca"):
        template = load_preprocessor_template(default_paths, variant)
        assert get_preprocessor_feature_columns(template) == list(MODEL_FEATURES)


def test_feature_inventory_roles(default_paths):
    inventory = _inventory(default_paths)
    assert list(inventory.columns) == [
        "feature",
        "type",
        "encoding_linear",
        "encoding_linear_pca",
        "role",
        "why_known_at_booking_creation",
    ]
    assert set(inventory["feature"]) == set(MODEL_FEATURES) | {TARGET_COLUMN, GROUP_COLUMN}
    predictors = inventory[inventory["role"] == "model input"]
    assert list(predictors["feature"]) == list(MODEL_FEATURES)
    assert list(inventory[inventory["role"] == "target"]["feature"]) == [TARGET_COLUMN]
    assert list(inventory[inventory["role"] == "CV group"]["feature"]) == [GROUP_COLUMN]


def test_prepare_inputs_source_labels():
    frame = prepare_inputs([_source_record()])
    assert list(frame.columns) == list(MODEL_FEATURES)
    row = frame.iloc[0]
    assert row["arrival_month"] == "7"
    assert row["arrival_dow"] == "4"
    assert int(row["total_nights"]) == 5
    assert int(row["has_company"]) == 0
    assert int(row["has_previous_cancellations"]) == 0
    assert row["Agent"] == "240"


def test_prepare_inputs_model_columns_equivalent():
    from_source = prepare_inputs([_source_record()])
    from_model = prepare_inputs([_model_record()])
    pd.testing.assert_frame_equal(from_source, from_model)


def test_prepare_inputs_second_source_record():
    record = _source_record()
    record.update({
        "StaysInWeekendNights": 2,
        "StaysInWeekNights": 0,
        "ArrivalDateYear": 2015,
        "ArrivalDateMonth": "December",
        "ArrivalDateDayOfMonth": 31,
        "IsRepeatedGuest": 1,
        "PreviousCancellations": 1,
        "Company": "ExampleCompany",
        "Agent": "9.0",
    })
    row = prepare_inputs([record]).iloc[0]
    assert row["arrival_month"] == "12"
    assert row["arrival_dow"] == "3"
    assert int(row["total_nights"]) == 2
    assert int(row["has_company"]) == 1
    assert int(row["has_previous_cancellations"]) == 1
    assert row["Agent"] == "9"


def test_year_guard():
    for year in (ALLOWED_ARRIVAL_YEAR_MIN - 1, ALLOWED_ARRIVAL_YEAR_MAX + 1):
        record = _source_record()
        record["ArrivalDateYear"] = year
        with pytest.raises(ValueError, match="ArrivalDateYear"):
            prepare_inputs([record])


def test_missing_required_field_raises():
    record = _source_record()
    del record["Meal"]
    with pytest.raises(ValueError, match="Meal"):
        prepare_inputs([record])
    model_record = _model_record()
    del model_record["LeadTime"]
    with pytest.raises(ValueError, match="LeadTime"):
        prepare_inputs([model_record])


def test_empty_records_raises():
    with pytest.raises(ValueError):
        prepare_inputs([])


def test_normalizers():
    assert normalize_arrival_month("July") == "7"
    assert normalize_arrival_month(7) == "7"
    assert normalize_arrival_month("07") == "7"
    assert normalize_arrival_dow("Friday") == "4"
    assert normalize_arrival_dow(4) == "4"
    assert normalize_agent_value("240.0") == "240"
    assert normalize_agent_value(9.0) == "9"
    assert normalize_agent_value("None") == "None"
    assert normalize_agent_value(None) == "None"
    assert normalize_agent_value("") == "None"
    with pytest.raises(ValueError):
        normalize_arrival_month("Smarch")
    with pytest.raises(ValueError):
        normalize_arrival_dow(7)


def test_test_file_has_no_dup_group(default_paths):
    header = pd.read_csv(default_paths.test_path, nrows=0, keep_default_na=False)
    assert GROUP_COLUMN not in header.columns
    for column in list(MODEL_FEATURES) + [TARGET_COLUMN]:
        assert column in header.columns