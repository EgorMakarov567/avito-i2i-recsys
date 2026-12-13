import duckdb

from src.temporal import prepare_split


def test_split_uses_its_own_cutoff_and_shared_eligibility():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE catalog AS SELECT * FROM (VALUES
              (-1,1,1,1),(2,1,1,1),(3,1,2,1),(4,1,1,NULL),(5,1,1,2),(6,2,1,1)
            ) t(item_id,microcat_id,location_id,region_id);
            CREATE TABLE history AS SELECT * FROM (VALUES
              (7,-1,'view',80),(7,-1,'view',90),(7,6,'view',100),
              (7,2,'first_text_message',99),(7,2,'first_text_message',100),
              (7,3,'first_text_message',100),(7,3,'first_text_message',101),
              (7,-1,'first_text_message',100),(7,4,'first_text_message',100),
              (7,5,'first_text_message',100),(7,6,'first_text_message',100),
              (7,8,'first_text_message',100),(8,4,'view',80),
              (9,3,'view',79),(8,3,'first_text_message',101),
              (7,3,'first_text_message',120)
            ) t(user_id,item_id,event_type,event_time_offset_us)
            """)
        prepare_split(con, cutoff=100, anchor_window=20, target_window=20)
        assert con.execute("SELECT request_id,anchor_view_offset_us FROM requests ORDER BY request_id").fetchall() == [
            ("r_7_-1", 90), ("r_8_4", 80),
        ]
        assert con.execute("SELECT * FROM targets").fetchall() == [("r_7_-1", 3)]
        assert con.execute("SELECT max(event_time_offset_us) FROM past").fetchone() == (99,)


def test_target_window_excludes_its_upper_boundary():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE catalog AS SELECT * FROM (VALUES
                (1,1,1,1),(2,1,1,1)
            ) t(item_id,microcat_id,location_id,region_id);
            CREATE TABLE history AS SELECT * FROM (VALUES
                (1,1,'view',99),(1,2,'first_text_message',120)
            ) t(user_id,item_id,event_type,event_time_offset_us)
            """)
        prepare_split(con, cutoff=100, anchor_window=20, target_window=20)
        assert con.execute("SELECT * FROM targets").fetchall() == []
