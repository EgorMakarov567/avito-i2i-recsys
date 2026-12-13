import duckdb
import pytest

from src.ranking_features import build_feature_stats, feature_query, feature_schema
from src.temporal import HOUR_US


@pytest.fixture
def feature_database():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE catalog AS SELECT * FROM (VALUES
              (-1,1,1,1),(2,1,1,1),(3,1,1,2)
            ) t(item_id,microcat_id,region_id,location_id);
            CREATE TABLE requests AS SELECT 'r' request_id,8 user_id,-1 anchor_item_id,
                75 anchor_view_offset_us,1 microcat_id,1 region_id,1 location_id;
            CREATE TABLE blocked (user_id INT,item_id INT);
            CREATE TABLE past AS SELECT * FROM (VALUES
              (8,-1,'view',75),(8,2,'view',80),(8,2,'favorite',85),(9,2,'view',90)
            ) t(user_id,item_id,event_type,event_time_offset_us);
            CREATE VIEW user_events AS SELECT * FROM past WHERE user_id=8;
            CREATE TABLE feature_pool AS SELECT * FROM (VALUES ('r',2,1,8.0),('r',3,2,7.0))
                t(request_id,candidate_item_id,rank,fusion_score);
            ALTER TABLE feature_pool ADD COLUMN source_features MAP(VARCHAR,STRUCT(score DOUBLE,rank BIGINT,raw_score DOUBLE,
                   support BIGINT,neighbor_rank BIGINT,anchor_score DOUBLE,max_seed_score DOUBLE,sum_seed_score DOUBLE,seed_count BIGINT));
            """)

        yield con


def feature_rows(con):
    build_feature_stats(con,100)
    query = feature_query(100)
    cursor = con.execute(f"SELECT * FROM ({query}) ORDER BY candidate_item_id")
    columns = [column[0] for column in cursor.description]
    assert columns[2:] == list(feature_schema())
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def test_point_in_time_join_keeps_cold_and_ignores_future_events(feature_database):
    con = feature_database
    before = feature_rows(con)
    con.execute("INSERT INTO past VALUES (8,2,'view',100),(8,3,'first_text_message',101)")
    assert feature_rows(con) == before
    assert len(before) == 2
    assert before[0]["ui_views"] == before[0]["ui_post_anchor_views"] == 1
    assert before[0]["item_unique_buyers"] == 2
    assert before[1]["item_cold"] == 1 and before[1]["item_first_age_hours"] is None
    assert before[1]["ui_views"] == 0 and before[1]["ui_last_view_age_hours"] is None


def test_rolling_window_lower_bound_is_inclusive(feature_database):
    con = feature_database
    con.execute("ALTER TABLE past ALTER event_time_offset_us TYPE BIGINT")
    for hours in (1,6,24,168):
        bound = 100-hours*HOUR_US
        con.execute("INSERT INTO past VALUES (8,2,'view',?),(8,2,'view',?)",[bound,bound-1])
    warm = feature_rows(con)[0]
    assert [warm[f"ui_v{h}"] for h in (1,6,24,168)] == [2,4,6,8]
    assert [warm[f"item_events_{h}"] for h in ("6h","24h","7d")] == [6,8,10]
