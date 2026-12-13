import duckdb

from src.eligibility import eligible_items


HOUR_US = 3_600_000_000


def prepare_split(
    con: duckdb.DuckDBPyConnection, cutoff: int, anchor_window: int,
    target_window: int | None, sample_requests: int | None = None, seed: int = 42,
) -> None:
    con.execute(f"CREATE OR REPLACE VIEW past AS SELECT * FROM history WHERE event_time_offset_us<{int(cutoff)}")
    if target_window is None:
        request_query = "SELECT * FROM public_requests"
    else:
        sample_clause = (
            f"ORDER BY hash(user_id,anchor_item_id,{int(seed)}),user_id,anchor_item_id LIMIT {int(sample_requests)}"
            if sample_requests else ""
        )
        con.execute(f"""
            CREATE OR REPLACE TABLE anchor_pairs AS
            SELECT user_id,item_id AS anchor_item_id,max(event_time_offset_us) AS anchor_view_offset_us
            FROM past WHERE event_type='view' AND event_time_offset_us>={int(cutoff-anchor_window)}
            GROUP BY user_id,item_id
            """)
        request_query = f"""
            SELECT concat('r_',user_id,'_',anchor_item_id) AS request_id,*
            FROM anchor_pairs {sample_clause}
            """
    con.execute(f"""
        CREATE OR REPLACE TABLE requests AS SELECT r.*,c.microcat_id,c.region_id,c.location_id
        FROM ({request_query}) r LEFT JOIN catalog c ON c.item_id=r.anchor_item_id
        """)
    con.execute("""
        CREATE OR REPLACE TABLE request_users AS SELECT DISTINCT user_id FROM requests;
        CREATE OR REPLACE TABLE user_events AS
        SELECT h.user_id,h.item_id,h.event_type,h.event_time_offset_us FROM past h
        SEMI JOIN request_users u USING (user_id);
        CREATE OR REPLACE TABLE blocked AS
        SELECT DISTINCT user_id,item_id FROM user_events WHERE event_type='first_text_message';
        """)
    if target_window is not None:
        eligible_items(con, f"""
            WITH messages AS (
                SELECT DISTINCT h.user_id,h.item_id FROM history h
                SEMI JOIN request_users u USING (user_id)
                WHERE event_type='first_text_message' AND event_time_offset_us>={int(cutoff)}
                  AND event_time_offset_us<{int(cutoff+target_window)}
            )
            SELECT r.request_id,m.item_id FROM messages m JOIN catalog c USING (item_id)
            JOIN requests r ON m.user_id=r.user_id AND c.microcat_id=r.microcat_id AND c.region_id=r.region_id
            """).create("targets")


def split_counts(con: duckdb.DuckDBPyConnection) -> dict:
    counts = con.execute("""
        SELECT (SELECT count(*) FROM anchor_pairs),count(*),
            count(*) FILTER (WHERE region_id IS NULL),
            (SELECT count(DISTINCT request_id) FROM targets),
            (SELECT count(*) FROM targets),(SELECT count(DISTINCT item_id) FROM targets)
        FROM requests
        """).fetchone()
    return dict(zip(("anchor_pairs", "requests", "unresolved_requests", "positive_requests",
                     "target_pairs", "unique_target_items"), counts))
