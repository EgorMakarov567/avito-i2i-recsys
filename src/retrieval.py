import duckdb

from src.eligibility import rank_candidates
from src.temporal import HOUR_US


POPULARITY = ("views", "messages", "weighted", "recent")
SCORE_SCALE = 1_000_000


def build_popularity(con: duckdb.DuckDBPyConnection, cutoff: int, settings: dict) -> None:
    views, favorites, messages = settings["popularity_weights"]
    half_life = settings["popularity_half_life_hours"] * HOUR_US
    con.execute("""
        CREATE OR REPLACE TEMP TABLE item_popularity AS
        SELECT item_id,count(*) AS events,
               count(*) FILTER (WHERE event_type='view') AS views,
               count(*) FILTER (WHERE event_type='first_text_message') AS messages,
               sum(weight)::BIGINT AS weighted,
               sum(round(1000000*weight*pow(2,(event_time_offset_us-?)/?))::BIGINT)::BIGINT AS recent
        FROM (
            SELECT item_id,event_type,event_time_offset_us,CASE event_type
              WHEN 'view' THEN ? WHEN 'favorite' THEN ? WHEN 'first_text_message' THEN ? ELSE 0 END AS weight
            FROM past
        ) GROUP BY item_id
        """, [cutoff, half_life, views, favorites, messages])
    con.execute("""
        CREATE OR REPLACE TEMP TABLE group_blocks AS
        SELECT b.user_id,c.microcat_id,c.region_id,count(*) AS n
        FROM blocked b JOIN catalog c USING (item_id)
        WHERE c.region_id IS NOT NULL GROUP BY ALL;
        CREATE OR REPLACE TEMP TABLE group_padding AS
        SELECT r.microcat_id,r.region_id,1+max(coalesce(b.n,0)) AS padding
        FROM requests r LEFT JOIN group_blocks b USING (user_id,microcat_id,region_id)
        WHERE r.region_id IS NOT NULL GROUP BY r.microcat_id,r.region_id;
        """)


def _save_ranked(con: duckdb.DuckDBPyConnection, table: str, query: str, limit: int) -> None:
    ranked = rank_candidates(con, query, limit)
    con.execute(f"CREATE OR REPLACE TEMP TABLE {table} AS {ranked.sql_query()}")


def popularity_candidates(con: duckdb.DuckDBPyConnection, variant: str, limit: int) -> None:
    if variant not in POPULARITY:
        raise ValueError(f"Unknown popularity variant {variant}")
    # The longest blocked list in a group bounds how far its initial top-K can shrink.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE group_top AS
        SELECT item_id,microcat_id,region_id,score FROM (
            SELECT c.item_id,c.microcat_id,c.region_id,g.padding,
                coalesce(p.{variant},0) AS score,
                row_number() OVER (PARTITION BY c.microcat_id,c.region_id
                    ORDER BY coalesce(p.{variant},0) DESC,c.item_id) AS group_rank
            FROM catalog c JOIN group_padding g USING (microcat_id,region_id)
            LEFT JOIN item_popularity p USING (item_id)
        ) WHERE group_rank<={int(limit)}+padding
        """)
    _save_ranked(con, "popularity", """
        SELECT r.request_id,p.item_id,p.score
        FROM requests r JOIN group_top p USING (microcat_id,region_id)
        """, limit)


def user_history(con: duckdb.DuckDBPyConnection, cutoff: int, settings: dict, limit: int) -> None:
    views, favorites = settings["history_weights"]
    half_life = settings["history_half_life_hours"] * HOUR_US
    con.execute("""
        CREATE OR REPLACE TEMP TABLE user_interest AS
        SELECT user_id,item_id,
            coalesce(sum(decay) FILTER (WHERE event_type='view'),0)*?
            +coalesce(max(decay) FILTER (WHERE event_type='favorite'),0)*? AS score
        FROM (
            SELECT user_id,item_id,event_type,round(1000000*pow(2,(event_time_offset_us-?)/?))::BIGINT AS decay
            FROM user_events WHERE event_type IN ('view','favorite')
        ) GROUP BY user_id,item_id
        """, [views, favorites, cutoff, half_life])
    bonus = round(SCORE_SCALE * settings["history_location_bonus"])
    _save_ranked(con, "personal", f"""
        SELECT r.request_id,i.item_id,
            i.score+CASE WHEN c.location_id=r.location_id THEN {bonus} ELSE 0 END AS score
        FROM user_interest i JOIN catalog c USING (item_id)
        JOIN requests r ON r.user_id=i.user_id AND c.microcat_id=r.microcat_id AND c.region_id=r.region_id
        """, limit)


def fuse(con: duckdb.DuckDBPyConnection, rrf_k: int, limit: int, *, history_first: bool = False) -> None:
    order_score = (
        f"CASE WHEN h.rank IS NOT NULL THEN {int(limit)}+1-h.rank ELSE -p.rank END"
        if history_first else
        f"coalesce(1.0/({int(rrf_k)}+p.rank),0)+coalesce(1.0/({int(rrf_k)}+h.rank),0)"
    )
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE fusion AS
        SELECT * FROM (
            SELECT *,row_number() OVER (PARTITION BY request_id ORDER BY score DESC,item_id) AS rank
            FROM (
                SELECT coalesce(p.request_id,h.request_id) AS request_id,
                    coalesce(p.item_id,h.item_id) AS item_id,
                    p.score AS popularity_score,p.rank AS popularity_rank,
                    h.score AS history_score,h.rank AS history_rank,
                    (p.rank IS NOT NULL)::INT+(h.rank IS NOT NULL)::INT AS source_count,
                    concat_ws('+',CASE WHEN p.rank IS NOT NULL THEN 'popularity' END,
                                  CASE WHEN h.rank IS NOT NULL THEN 'history' END) AS source,
                    {order_score} AS score
                FROM popularity p FULL JOIN personal h USING (request_id,item_id)
            )
        ) WHERE rank<={int(limit)}
        """)
