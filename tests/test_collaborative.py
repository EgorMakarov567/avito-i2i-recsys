import duckdb

from src.collaborative import build_event_index, build_links, build_seeds


def test_symmetric_and_directed_links_use_only_unique_pre_cutoff_events():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE catalog AS SELECT * FROM (VALUES
              (-3,1,1),(4,1,1),(5,1,1),(6,2,1),(7,1,1)
            ) t(item_id,microcat_id,region_id);
            CREATE TABLE past AS SELECT * FROM (VALUES
              (1,-3,'view',80),(1,-3,'view',80),(1,4,'view',81),
              (1,4,'first_text_message',82),(1,5,'first_text_message',79),
              (1,6,'view',81),(1,7,'first_text_message',100)
            ) t(user_id,item_id,event_type,event_time_offset_us);
            CREATE TABLE seed_items AS SELECT * FROM (VALUES (-3),(4)) t(item_id);
            """)
        settings = {"events_per_buyer": 16, "event_weights": [1, 3, 5],
                    "covisit_hours": 1, "transition_hours": 1, "neighbor_limit": 10,
                    "support_smoothing": 2}
        build_event_index(con, 100, settings)
        build_links(con, settings)
        assert con.execute("""
            SELECT seed_item_id,item_id,support FROM links WHERE source='covisit' AND item_id IN (-3,4)
            ORDER BY seed_item_id
            """).fetchall() == [(-3,4,1),(4,-3,1)]
        assert con.execute("""
            SELECT seed_item_id,item_id,support FROM links WHERE source='transition'
            """).fetchall() == [(-3,4,1)]
        assert con.execute("SELECT count(*) FROM links WHERE item_id IN (6,7)").fetchone()[0] == 0


def test_seed_freshness_uses_negative_common_cutoff():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE catalog AS SELECT 4 item_id,1 microcat_id,1 region_id;
            CREATE TABLE requests AS SELECT 'r' request_id,1 user_id,-3 anchor_item_id,1 microcat_id,1 region_id;
            CREATE TABLE user_events AS SELECT 1 user_id,4 item_id,'view' event_type,-7200000000 event_time_offset_us;
            """)
        build_seeds(con, -3600000000, {"seed_limit": 3, "seed_half_life_hours": 1})
        assert con.execute("SELECT item_id,seed_weight FROM seeds ORDER BY is_anchor DESC").fetchall() == [
            (-3,1.0), (4,0.5),
        ]


def test_seed_pool_reserves_recent_favorite_and_excludes_future_view():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE catalog AS SELECT item_id,1 microcat_id,1 region_id FROM range(4) t(item_id);
            CREATE TABLE requests AS SELECT 'r' request_id,1 user_id,0 anchor_item_id,1 microcat_id,1 region_id;
            CREATE TABLE user_events AS SELECT * FROM (VALUES
              (1,1,'favorite',-3600000000),(1,2,'view',-1),(1,3,'view',0)
            ) e(user_id,item_id,event_type,event_time_offset_us)
            """)
        build_seeds(con, 0, {"seed_limit": 3,"seed_half_life_hours": 1,"seed_favorite_limit": 1})
        assert con.execute("SELECT item_id FROM seeds ORDER BY item_id").fetchall() == [(0,), (1,), (2,)]
        assert con.execute("SELECT seed_weight FROM seeds WHERE item_id=1").fetchone()[0] == 0.75
