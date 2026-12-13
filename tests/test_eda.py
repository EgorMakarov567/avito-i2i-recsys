import duckdb
import pytest

from test_data import dataset
from src.eda import analyze


def test_eda_counts_distinct_pairs_and_applies_message_exclusions(dataset):
    with duckdb.connect() as con:
        summary = analyze(con, dataset)
    assert summary["interactions"]["unique_pairs"] == 3
    assert summary["interactions"]["sparsity"] == pytest.approx(0.25)
    assert summary["coverage"]["catalog_history_fraction"] == pytest.approx(2 / 3)
    assert summary["requests"]["eligible"]["max"] == 0


def test_missing_anchor_region_leaves_candidate_count_unresolved(dataset):
    with duckdb.connect() as con:
        con.execute(f"COPY (SELECT 10 item_id,1 microcat_id,1 location_id,NULL::INT region_id) TO '{(dataset / 'catalog.parquet').as_posix()}' (FORMAT PARQUET)")
        summary = analyze(con, dataset)
    assert summary["requests"]["unresolved_candidate_counts"] == 1
    assert summary["requests"]["eligible"]["count"] == 0
