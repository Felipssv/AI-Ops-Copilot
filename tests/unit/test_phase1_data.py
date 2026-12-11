from pathlib import Path

import pandas as pd
import pytest

from ai_ops_copilot.data.analytics import compare_groups, compute_overview_metrics
from ai_ops_copilot.data.generator import (
    generate_synthetic_dataset,
    generate_synthetic_orders_df,
)
from ai_ops_copilot.data.ingestion import load_orders_csv, validate_uploaded_csv_bytes
from ai_ops_copilot.data.validation import validate_orders_dataframe
from ai_ops_copilot.domain.datasets import QualityIssueCode, SyntheticDatasetConfig
from ai_ops_copilot.domain.exceptions import InvalidFileFormatError

def test_ca_data_01_synthetic_reproducibility(tmp_path: Path) -> None:
    config = SyntheticDatasetConfig(
        number_of_orders=500,
        random_seed=42,
        late_tolerance_minutes=5,
    )
    res1 = generate_synthetic_dataset(config, tmp_path / "run1", dataset_id="ds_1")
    res2 = generate_synthetic_dataset(config, tmp_path / "run2", dataset_id="ds_2")

    assert res1.records == 500
    assert res1.file_hash == res2.file_hash

def test_ca_data_02_validation_and_late_rule() -> None:
    config = SyntheticDatasetConfig(
        number_of_orders=500,
        random_seed=42,
        late_tolerance_minutes=5,
        inject_quality_issues_rate=0.04,
    )
    df = generate_synthetic_orders_df(config)
    outcome = validate_orders_dataframe(df, dataset_id="ds_val", late_tolerance_minutes=5)

    assert outcome.report.invalid_records > 0
    assert len(outcome.valid_df) == outcome.report.valid_records

    expected_late = (
        outcome.valid_df["actual_prep_minutes"] + outcome.valid_df["actual_delivery_minutes"]
    ) > (
        outcome.valid_df["estimated_prep_minutes"]
        + outcome.valid_df["estimated_delivery_minutes"]
        + 5
    )
    assert (outcome.valid_df["is_late"] == expected_late).all()

def test_ca_data_03_reject_invalid_csv(tmp_path: Path) -> None:
    with pytest.raises(InvalidFileFormatError):
        load_orders_csv(tmp_path / "nao_existe.csv")

    bad_csv = tmp_path / "incompleto.csv"
    pd.DataFrame({"order_id": ["ORD-1"], "region": ["south"]}).to_csv(bad_csv, index=False)

    with pytest.raises(InvalidFileFormatError):
        load_orders_csv(bad_csv)

def test_ca_data_04_analytics_metrics_fidelity() -> None:
    df = generate_synthetic_orders_df(SyntheticDatasetConfig(number_of_orders=400, random_seed=7))
    overview = compute_overview_metrics(df, dataset_id="ds_metrics")
    by_region = compare_groups(df, dataset_id="ds_metrics", group_by="region", metric="late_rate")
    by_vehicle = compare_groups(df, dataset_id="ds_metrics", group_by="vehicle_type", metric="late_rate")
    by_weather = compare_groups(df, dataset_id="ds_metrics", group_by="weather_condition", metric="late_rate")

    assert overview.total_orders == 400
    assert overview.late_orders + overview.on_time_orders == 400
    assert abs(overview.late_rate - float(df["is_late"].mean())) < 1e-4
    assert sum(item.sample_count for item in by_region.results) == 400
    assert sum(item.sample_count for item in by_vehicle.results) == 400
    assert sum(item.sample_count for item in by_weather.results) == 400


def test_upload_csv_security_validation() -> None:
    valid_csv = (
        "order_id,created_at,region,order_category,vehicle_type,weather_condition,order_value,"
        "estimated_prep_minutes,estimated_delivery_minutes,actual_prep_minutes,actual_delivery_minutes,is_late\n"
        "ORD-1,2026-01-01T12:00:00,central,meal,motorcycle,sunny,100.0,15,20,16,21,False\n"
    ).encode("utf-8")

    # 1. CSV válido passa e retorna DataFrame
    df_ok = validate_uploaded_csv_bytes(valid_csv, filename="pedidos.csv", content_type="text/csv")
    assert len(df_ok) == 1

    # 2. Rejeita extensão inválida e path traversal
    with pytest.raises(InvalidFileFormatError):
        validate_uploaded_csv_bytes(valid_csv, filename="payload.exe", content_type="text/csv")
    with pytest.raises(InvalidFileFormatError):
        validate_uploaded_csv_bytes(valid_csv, filename="../secrets.csv", content_type="text/csv")

    # 3. Rejeita tamanho acima do limite
    with pytest.raises(InvalidFileFormatError):
        validate_uploaded_csv_bytes(valid_csv, filename="big.csv", max_bytes=20)

    # 4. Rejeita bytes nulos e assinaturas binárias/scripts disfarçados de .csv
    for evil in (
        b"MZ\x90\x00executavel",
        b"PK\x03\x04zipped",
        b"%PDF-1.4\n...",
        b"<html><script>alert(1)</script></html>",
        b"order_id\x00,col\n1,2\n",
    ):
        with pytest.raises(InvalidFileFormatError):
            validate_uploaded_csv_bytes(evil, filename="disguised.csv", content_type="text/csv")

    # 5. Rejeita CSV Formula Injection em campos textuais
    formula_csv = (
        "order_id,created_at,region,order_category,vehicle_type,weather_condition,order_value,"
        "estimated_prep_minutes,estimated_delivery_minutes,actual_prep_minutes,actual_delivery_minutes,is_late\n"
        "=CMD|'/C calc'!A0,2026-01-01T12:00:00,central,meal,motorcycle,sunny,100.0,15,20,16,21,False\n"
    ).encode("utf-8")
    with pytest.raises(InvalidFileFormatError):
        validate_uploaded_csv_bytes(formula_csv, filename="formula.csv", content_type="text/csv")

    # 6. Rejeita excesso de colunas ("column bomb") antes mesmo do Pandas e excesso de linhas (nrows)
    wide_header = ",".join([f"col_{i}" for i in range(60)])
    wide_csv = f"{wide_header}\n" + ",".join(["1"] * 60)
    with pytest.raises(InvalidFileFormatError):
        validate_uploaded_csv_bytes(wide_csv.encode("utf-8"), filename="wide.csv", content_type="text/csv")

    two_rows_csv = (
        "order_id,created_at,region,order_category,vehicle_type,weather_condition,order_value,"
        "estimated_prep_minutes,estimated_delivery_minutes,actual_prep_minutes,actual_delivery_minutes,is_late\n"
        "ORD-1,2026-01-01T12:00:00,central,meal,motorcycle,sunny,100.0,15,20,16,21,False\n"
        "ORD-2,2026-01-01T12:05:00,south,snack,scooter,cloudy,50.0,10,15,12,18,False\n"
    ).encode("utf-8")
    with pytest.raises(InvalidFileFormatError):
        validate_uploaded_csv_bytes(two_rows_csv, filename="many_rows.csv", max_rows=1)