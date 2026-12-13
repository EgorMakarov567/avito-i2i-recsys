import hashlib

import duckdb
import pytest

from scripts.retrieve import validation_inputs
from src.retrieval_metrics import SEGMENTS, score_matches


def test_validation_cache_checks_cutoff_ids_and_actual_data_paths(tmp_path):
    db = tmp_path / "slice.duckdb"
    parquet = tmp_path / "actual.parquet"
    with duckdb.connect(str(db)) as con:
        con.execute("COPY (SELECT -11 AS event_time_offset_us) TO ?", [str(parquet)])
        quoted = parquet.as_posix()
        con.execute(f"""
            CREATE VIEW catalog AS SELECT * FROM read_parquet('{quoted}');
            CREATE VIEW history AS SELECT * FROM read_parquet('{quoted}');
            CREATE VIEW past AS SELECT * FROM history WHERE event_time_offset_us<-10;
            CREATE TABLE requests AS SELECT 'request' request_id;
            """)
    sha = hashlib.sha256(b"request").hexdigest()
    assert validation_inputs(db, -10, sha) == [parquet, parquet]
    with pytest.raises(ValueError, match="cutoff"):
        validation_inputs(db, -20, sha)
    with pytest.raises(ValueError, match="Request IDs"):
        validation_inputs(db, -10, "other")


def test_recall_cutoffs_use_actual_ranks_and_all_targets():
    fields = {name: name=="viewed" for name in SEGMENTS}
    row = ([{"rank": 50, **fields}, {"rank": 200, **fields}, {"rank": None, **fields}],)
    result = score_matches([row], 2, 1)
    assert result["positive"]["recall_at_50"] == 1/3
    assert result["positive"]["recall_at_100"] == 1/3
    assert result["positive"]["recall_at_200"] == result["positive"]["recall_at_300"] == 2/3
    assert result["all"]["recall_at_300"] == 1/3
    assert result["segments"]["viewed"]["recall_at_300"] == 2/3
