import duckdb

from src.eligibility import rank_candidates
from src.retrieval import build_popularity, fuse, popularity_candidates, user_history
from src.temporal import prepare_split


def test_filters_duplicates_contacts_anchor_unknowns_and_stabilizes_ties():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE catalog AS SELECT * FROM (VALUES
              (-2,1,1,1),(-1,1,1,1),(1,1,1,1),(2,1,1,1),(3,1,1,2),(4,1,1,NULL)
            ) t(item_id,microcat_id,location_id,region_id);
            CREATE TABLE requests AS SELECT * FROM (VALUES
              ('a',7,1,1,1),('b',7,4,1,NULL),('c',7,8,NULL,NULL)
            ) t(request_id,user_id,anchor_item_id,microcat_id,region_id);
            CREATE TABLE blocked AS SELECT 7 user_id,2 item_id
            """)
        query = """
            SELECT request_id,item_id,score FROM requests CROSS JOIN
            (VALUES (-1,5),(-1,4),(-2,5),(1,7),(2,9),(3,8),(4,8),(8,7)) p(item_id,score)
            """
        actual = rank_candidates(con, query, 10).order("rank").fetchall()
    assert actual == [("a", -2, 5, 1), ("a", -1, 5, 2)]


def test_retrieval_extends_population_past_blocks_and_records_fusion_sources():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE catalog AS SELECT * FROM (VALUES
              (1,1,1,1),(2,1,1,1),(3,1,1,1),(-4,1,2,1)
            ) t(item_id,microcat_id,location_id,region_id);
            CREATE TABLE history AS SELECT * FROM (VALUES
              (7,1,'view',99),(7,2,'first_text_message',90),(8,2,'view',20),
              (8,2,'view',21),(7,3,'favorite',70),(7,3,'view',70),(7,-4,'view',100)
            ) t(user_id,item_id,event_type,event_time_offset_us);
            CREATE TABLE public_requests AS SELECT 'a' request_id,7 user_id,1 anchor_item_id,99 anchor_view_offset_us
            """)
        prepare_split(con, 100, 20, None)
        settings = {"popularity_weights": [1,3,10], "popularity_half_life_hours": 72,
                    "history_weights": [1,3], "history_half_life_hours": 48,
                    "history_location_bonus": 0.1}
        build_popularity(con, 100, settings)
        popularity_candidates(con, "views", 2)
        assert con.execute("SELECT item_id,score FROM popularity ORDER BY rank").fetchall() == [(3, 1), (-4, 0)]
        user_history(con, 100, settings, 2)
        assert con.execute("SELECT item_id FROM personal").fetchall() == [(3,)]
        fuse(con, 60, 2)
        assert con.execute("SELECT item_id,popularity_rank,history_rank,source_count FROM fusion ORDER BY rank").fetchall() == [
            (3, 1, 1, 2), (-4, 2, None, 1),
        ]
        popularity_candidates(con, "messages", 2)
        assert con.execute("SELECT item_id FROM popularity ORDER BY rank").fetchall() == [(-4,), (3,)]
        fuse(con, 60, 2, history_first=True)
        assert con.execute("SELECT item_id FROM fusion ORDER BY rank").fetchall() == [(3,), (-4,)]
