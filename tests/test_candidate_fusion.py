import duckdb
import pytest

from src.candidate_fusion import candidate_order
from src.candidate_sources import cold_candidates, create_sources
from src.retrieval_experiments import export_pool


def test_fusion_protects_history_and_deduplicates_sources():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE sources AS SELECT * FROM (VALUES
              ('r',-10,'history',1),('r',-10,'cold',1),('r',8,'popularity',1),
              ('r',9,'popularity',2),('r',9,'cold',2),('r',7,'cold',3)
            ) p(request_id,item_id,source,rank)
            """)
        settings = {"candidate_limit":3, "protected_history":1, "rrf_k":60,
                    "weights":{"history":4,"popularity":1,"cold":0.3},
                    "quotas":{"history":1,"popularity":1,"cold":1}}
        sql = candidate_order("sources", ["history","cold","popularity"], "weighted", settings)
        assert con.execute(f"SELECT item_id,rank FROM ({sql}) ORDER BY rank").fetchall() == [
            (-10,1),(9,2),(8,3),
        ]
        assert con.execute(f"SELECT item_id,rank FROM ({sql}) ORDER BY rank").fetchall() == [
            (-10,1),(9,2),(8,3),
        ]


def test_cold_candidates_match_location_preferences_and_exclude_warm_items():
    with duckdb.connect() as con:
        create_sources(con)
        con.execute("""
            CREATE TABLE catalog AS SELECT * FROM (VALUES
              (1,1,1,1),(2,1,1,2),(-3,1,1,2),(4,1,1,1),(5,1,2,2),(6,1,NULL,2)
            ) t(item_id,microcat_id,region_id,location_id);
            CREATE TABLE requests AS SELECT 'r' request_id,1 user_id,1 anchor_item_id,1 microcat_id,1 region_id,1 location_id;
            CREATE TABLE blocked (user_id INT,item_id INT);
            CREATE TABLE user_events AS SELECT 1 user_id,2 item_id,'favorite' event_type;
            CREATE TABLE item_popularity AS SELECT 2 item_id;
            """)
        cold_candidates(con, 3)
        assert con.execute("SELECT item_id,rank,support,anchor_score FROM sources ORDER BY rank").fetchall() == [
            (4,1,0,1.0),(-3,2,1,0.0),
        ]


def test_candidate_pool_preserves_source_ranks_and_scores_in_parquet(tmp_path):
    with duckdb.connect() as con:
        create_sources(con)
        con.execute("""
            CREATE TABLE catalog AS SELECT 3 item_id,1 microcat_id,1 region_id;
            CREATE TABLE requests AS SELECT 'r' request_id,1 user_id,-4 anchor_item_id,1 microcat_id,1 region_id;
            CREATE TABLE blocked (user_id INT,item_id INT);
            INSERT INTO sources BY NAME SELECT 'r' AS request_id,3 AS item_id,'history' AS source,
                1 AS rank,12.5 AS score;
            INSERT INTO sources BY NAME SELECT 'r' AS request_id,3 AS item_id,'covisit' AS source,
                2 AS rank,0.3 AS score,2 AS support,0.4 AS anchor_score;
            """)
        result = export_pool(con, tmp_path, ["history","covisit"], "priority",
                             {"candidate_limit":3,"rrf_k":60,"protected_history":1}, -1)
        row = con.execute("""
            SELECT request_id,candidate_item_id,cutoff_us,rank,source_count,
                source_features['history'].score,source_features['covisit'].rank,
                source_features['covisit'].anchor_score
            FROM read_parquet(?)
            """, [result["directory"] + "/*.parquet"]).fetchone()
        assert row == ("r",3,-1,1,2,12.5,2,0.4)
        with pytest.raises(ValueError, match="coverage"):
            export_pool(con, tmp_path, ["history","covisit"], "priority",
                        {"candidate_limit":3,"rrf_k":60,"protected_history":1}, -1, expected_covered=2)
        assert list(tmp_path.iterdir()) == [tmp_path / result["directory"]]
