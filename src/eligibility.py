import duckdb


def eligible_items(con: duckdb.DuckDBPyConnection, proposed_sql: str) -> duckdb.DuckDBPyRelation:
    """Filter a query with request_id, item_id and any additional source columns."""
    return con.sql(f"""
        SELECT p.* FROM ({proposed_sql}) p
        JOIN requests r USING (request_id)
        JOIN catalog c ON c.item_id=p.item_id
            AND c.microcat_id=r.microcat_id AND c.region_id=r.region_id
        ANTI JOIN blocked b ON b.user_id=r.user_id AND b.item_id=p.item_id
        WHERE p.item_id<>r.anchor_item_id
        """)


def rank_candidates(con: duckdb.DuckDBPyConnection, proposed_sql: str, limit: int) -> duckdb.DuckDBPyRelation:
    eligible_items(con, proposed_sql).create_view("_eligible", replace=True)
    return con.sql(f"""
        SELECT request_id,item_id,score,rank FROM (
            SELECT *,row_number() OVER (PARTITION BY request_id ORDER BY score DESC,item_id) AS rank
            FROM (SELECT request_id,item_id,max(score) AS score FROM _eligible GROUP BY ALL)
        ) WHERE rank<={int(limit)}
        """)
