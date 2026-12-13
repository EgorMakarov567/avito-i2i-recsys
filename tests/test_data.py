from pathlib import Path

import duckdb
import pytest

from src.data import validate_data


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    tables = {
        "catalog": "SELECT * FROM (VALUES (10,1,1,1),(11,1,1,1),(12,2,2,2)) t(item_id,microcat_id,location_id,region_id)",
        "history": "SELECT * FROM (VALUES (1,10,'view',-3000000,1,1,1),(1,10,'view',-2000000,1,1,1),(1,11,'first_text_message',-1000000,1,1,1),(2,10,'favorite',-1000000,1,1,1)) t(user_id,item_id,event_type,event_time_offset_us,microcat_id,location_id,region_id)",
        "requests": "SELECT 1 request_id, 1 user_id, 10 anchor_item_id, -2000000 anchor_view_offset_us",
    }
    with duckdb.connect() as con:
        for name, query in tables.items():
            con.execute(f"COPY ({query}) TO '{(tmp_path / (name + '.parquet')).as_posix()}' (FORMAT PARQUET)")
    return tmp_path


def test_loads_valid_parquet_contract(dataset: Path):
    with duckdb.connect() as con:
        result = validate_data(con, dataset)
    assert {name: info['rows'] for name, info in result.items()} == {
        "catalog": 3, "history": 4, "requests": 1,
    }


def test_accepts_signed_anonymized_ids_string_requests_and_missing_region(dataset: Path):
    with duckdb.connect() as con:
        con.execute(f"COPY (SELECT -1 item_id,1 microcat_id,1 location_id,NULL::INT region_id) TO '{(dataset / 'catalog.parquet').as_posix()}' (FORMAT PARQUET)")
        con.execute(f"COPY (SELECT 'r_1' request_id,-1 user_id,-1 anchor_item_id,-1::BIGINT anchor_view_offset_us) TO '{(dataset / 'requests.parquet').as_posix()}' (FORMAT PARQUET)")
        result = validate_data(con, dataset)
    assert result["catalog"]["region_id_nulls"] == 1


@pytest.mark.parametrize("query,table,message", [
    ("SELECT 1 item_id", "catalog", "missing columns"),
    ("SELECT * FROM (VALUES (1,1,1,1),(1,1,1,1)) t(item_id,microcat_id,location_id,region_id)", "catalog", "duplicate item_id"),
    ("SELECT NULL::INT item_id,1 microcat_id,1 location_id,1 region_id", "catalog", "null required"),
    ("SELECT 1 user_id,10 item_id,'click' event_type,-1::BIGINT event_time_offset_us,1 microcat_id,1 location_id,1 region_id", "history", "unknown event_type"),
    ("SELECT 1 item_id,1 microcat_id,'location' location_id,1 region_id", "catalog", "invalid type"),
])
def test_rejects_invalid_data_contract(dataset: Path, query: str, table: str, message: str):
    with duckdb.connect() as con:
        con.execute(f"COPY ({query}) TO '{(dataset / (table + '.parquet')).as_posix()}' (FORMAT PARQUET)")
        with pytest.raises(ValueError, match=message):
            validate_data(con, dataset)
