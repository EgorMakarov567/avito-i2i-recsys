import duckdb

from src.temporal_audit import recompute_targets, verify_windows


def test_independent_truth_uses_first_contact_and_half_open_window():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE audit_requests AS SELECT 'r' request_id,3 user_id,-1 anchor_item_id;
            CREATE TABLE catalog AS SELECT * FROM (VALUES
              (-1,1,1),(2,1,1),(3,1,1),(4,1,1),(5,1,2),(6,2,1),(7,1,NULL)
            ) t(item_id,microcat_id,region_id);
            CREATE TABLE history AS SELECT * FROM (VALUES
              (3,2,'first_text_message',99),(3,2,'first_text_message',100),
              (3,3,'first_text_message',100),(3,3,'first_text_message',100),
              (3,4,'first_text_message',120),(3,5,'first_text_message',101),
              (3,6,'first_text_message',101),(3,7,'first_text_message',101),
              (3,-1,'first_text_message',102),(2,4,'first_text_message',102)
            ) t(user_id,item_id,event_type,event_time_offset_us);
            """)
        recompute_targets(con,100,20)
        assert con.execute("SELECT * FROM independent_targets").fetchall()==[("r",3)]
    assert verify_windows({"train":-120,"eval":-96},24)
    assert not verify_windows({"train":-119,"eval":-96},24)
