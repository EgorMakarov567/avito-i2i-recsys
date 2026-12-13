import duckdb
import pytest

from src.item_cf import build_cf


def test_cf_cosine_uses_full_item_norms_with_query_only_neighbor_rows():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE seed_items AS SELECT -2 item_id;
            CREATE TABLE graph_events AS SELECT * FROM (VALUES
              (1,-2,'view',1,1,0),(1,3,'favorite',1,1,0),
              (2,-2,'view',1,1,0),(2,3,'view',1,1,0),
              (3,3,'view',1,1,0),(1,4,'view',1,1,0),
              (1,5,'view',2,1,1)
            ) t(user_id,item_id,event_type,microcat_id,region_id,bucket)
            """)
        settings = {"event_weights": [1,3,5], "neighbor_limit": 3, "bm25_k1": 1.2, "bm25_b": 0.75}
        build_cf(con, settings)
        neighbors = con.execute("""
            SELECT seed_item_id,item_id,support,normalized_score FROM cf_links
            WHERE source='cf_binary' ORDER BY neighbor_rank
            """).fetchall()
        assert [row[:3] for row in neighbors] == [(-2,3,2),(-2,4,1)]
        assert neighbors[0][3] == pytest.approx(0.816496581)
        assert neighbors[1][3] == pytest.approx(0.707106781)
        assert con.execute("SELECT count(DISTINCT source) FROM cf_links").fetchone()[0] == 3
