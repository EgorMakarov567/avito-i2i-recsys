import duckdb
import pytest

from src.experiments import check_submission


def test_submission_checks_signed_ids_eligibility_and_empty_lists(tmp_path):
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE catalog AS SELECT * FROM (VALUES (1,1,1),(-2,1,1)) t(item_id,microcat_id,region_id);
            CREATE TABLE requests AS SELECT * FROM (VALUES ('a',7,1,1,1),('b',8,3,NULL,NULL))
                t(request_id,user_id,anchor_item_id,microcat_id,region_id);
            CREATE TABLE public_requests AS SELECT request_id FROM requests;
            CREATE TABLE blocked (user_id INT,item_id INT);
            """)
        path = tmp_path / "answer.csv"
        path.write_text("request_id,item_ids\na,-2\nb,\n", encoding="utf-8")
        stats = check_submission(con, path)
        assert (stats["requests"], stats["recommendations"], stats["empty_requests"]) == (2, 1, 1)
        path.write_text("request_id,item_ids\na,1\nb,\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Ineligible"):
            check_submission(con, path)
