import hashlib
from pathlib import Path

from src.candidate_fusion import SOURCE_NAMES
from src.temporal import HOUR_US


SOURCE_FIELDS = ("score","rank","raw_score","support","neighbor_rank","anchor_score",
                 "max_seed_score","sum_seed_score","seed_count")
WINDOWS = (1, 6, 24, 168)


def build_feature_stats(con, cutoff: int, reuse: bool = False) -> None:
    cutoff = int(cutoff)
    key = hashlib.sha256(Path(__file__).read_bytes()+str(cutoff).encode()).hexdigest()
    con.execute("CREATE TABLE IF NOT EXISTS feature_stats_version (version VARCHAR)")
    if reuse and con.execute("SELECT count(*) FROM feature_stats_version WHERE version=?", [key]).fetchone()[0]:
        return
    windows = ", ".join(f"count(*) FILTER(WHERE event_time_offset_us>={cutoff-hours*HOUR_US}) AS h{hours}"
                        for hours in WINDOWS)
    ui_windows = ", ".join(f"count(*) FILTER(WHERE event_type='view' AND "
                           f"event_time_offset_us>={cutoff-hours*HOUR_US}) AS v{hours}" for hours in WINDOWS)
    con.execute("BEGIN")
    con.execute(f"""
        CREATE OR REPLACE TABLE item_stats AS
        SELECT item_id,count(*) AS events,count(DISTINCT user_id) AS buyers,
            count(*) FILTER(WHERE event_type='view') AS views,
            count(*) FILTER(WHERE event_type='favorite') AS favorites,
            count(*) FILTER(WHERE event_type='first_text_message') AS messages,
            count(DISTINCT user_id) FILTER(WHERE event_type='first_text_message') AS contact_buyers,
            count(*) FILTER(WHERE event_type='first_text_message'
                AND event_time_offset_us>={cutoff-24*HOUR_US}) AS contacts24,
            min(event_time_offset_us) AS first_time,max(event_time_offset_us) AS last_time,{windows}
        FROM past WHERE event_time_offset_us<{cutoff} GROUP BY item_id ORDER BY item_id;

        CREATE OR REPLACE TABLE buyer_stats AS
        SELECT user_id,count(*) AS events,count(DISTINCT item_id) AS distinct_items,
            count(*) FILTER(WHERE event_type='favorite') AS favorites,
            count(*) FILTER(WHERE event_type='first_text_message') AS messages,
            count(DISTINCT item_id) FILTER(WHERE event_type='first_text_message') AS contact_items,{windows}
        FROM past WHERE event_time_offset_us<{cutoff} GROUP BY user_id;

        CREATE OR REPLACE TABLE ui_stats AS
        SELECT user_id,item_id,count(*) AS events,
            count(*) FILTER(WHERE event_type='view') AS views,
            count(*) FILTER(WHERE event_type='favorite') AS favorites,
            min(event_time_offset_us) FILTER(WHERE event_type='view') AS first_view,
            max(event_time_offset_us) FILTER(WHERE event_type='view') AS last_view,
            max(event_time_offset_us) FILTER(WHERE event_type='favorite') AS last_favorite,{ui_windows}
        FROM user_events WHERE event_time_offset_us<{cutoff} GROUP BY user_id,item_id;

        CREATE OR REPLACE TABLE buyer_locations AS
        SELECT u.user_id,c.microcat_id,c.region_id,c.location_id,sum(u.events)::BIGINT AS events
        FROM ui_stats u JOIN catalog c USING(item_id)
        WHERE c.region_id IS NOT NULL GROUP BY ALL;

        CREATE OR REPLACE TABLE buyer_groups AS
        SELECT user_id,microcat_id,region_id,sum(events)::BIGINT AS events,count(*) AS locations
        FROM buyer_locations GROUP BY ALL;

        CREATE OR REPLACE TABLE request_context AS
        WITH sizes AS (
            SELECT c.microcat_id,c.region_id,count(*) AS n FROM catalog c
            SEMI JOIN (SELECT DISTINCT microcat_id,region_id FROM requests) r USING(microcat_id,region_id)
            GROUP BY ALL
        ), exclusions AS (
            SELECT b.user_id,c.microcat_id,c.region_id,count(*) AS n
            FROM blocked b JOIN catalog c USING(item_id) GROUP BY ALL
        )
        SELECT r.request_id,s.n-coalesce(e.n,0)-(a.item_id IS NULL)::INT AS eligible_items
        FROM requests r LEFT JOIN sizes s USING(microcat_id,region_id)
        LEFT JOIN exclusions e USING(user_id,microcat_id,region_id)
        LEFT JOIN blocked a ON a.user_id=r.user_id AND a.item_id=r.anchor_item_id;
        """)
    con.execute("DELETE FROM feature_stats_version")
    con.execute("INSERT INTO feature_stats_version VALUES (?)", [key])
    con.execute("COMMIT")


def feature_columns(cutoff: int) -> dict[str, tuple[str, str, str]]:
    cols: dict[str, tuple[str, str, str]] = {}

    def add(group, name, expression, dtype="FLOAT"):
        cols[name] = (group, dtype, expression)

    for source in SOURCE_NAMES:
        ref = f"p.source_features['{source}']"
        add("retrieval", f"{source}_present", f"{ref}.rank IS NOT NULL", "BOOLEAN")
        for field in SOURCE_FIELDS:
            dtype = "USMALLINT" if field in ("rank","neighbor_rank","seed_count") else "FLOAT"
            add("retrieval", f"{source}_{field}", f"{ref}.{field}", dtype)
        add("context",f"{source}_count_in_pool",
            f"count({ref}.rank) OVER (PARTITION BY p.request_id)","USMALLINT")
    add("retrieval","fusion_rank","p.rank","USMALLINT")
    add("retrieval","fusion_score","p.fusion_score")
    add("retrieval","source_count","coalesce(len(map_keys(p.source_features)),0)","UTINYINT")

    for field in ("views","favorites",*(f"v{h}" for h in WINDOWS)):
        add("user_item",f"ui_{field}",f"coalesce(ui.{field},0)","UINTEGER")
    for name, expr in (("has_favorite","coalesce(ui.favorites,0)>0"),("seen","ui.events IS NOT NULL")):
        add("user_item",f"ui_{name}",expr,"BOOLEAN")
    for field in ("first_view","last_view","last_favorite"):
        add("user_item",f"ui_{field}_age_hours",f"(({cutoff})-ui.{field})/{HOUR_US}.0")
    add("user_item","ui_view_span_hours",f"(ui.last_view-ui.first_view)/{HOUR_US}.0")
    add("user_item","ui_post_anchor_views","coalesce(post.views,0)","UINTEGER")
    add("user_item","ui_post_anchor_favorites","coalesce(post.favorites,0)","UINTEGER")

    for name, field in (
        ("events","events"),("views","views"),("favorites","favorites"),("messages","messages"),
        ("unique_buyers","buyers"),("contacts_24h","contacts24"),("events_6h","h6"),("events_24h","h24"),
        ("events_7d","h168"),
    ):
        add("item",f"item_{name}",f"coalesce(i.{field},0)","UINTEGER")
    add("item","item_contact_conversion","(i.contact_buyers+2.0)/(i.buyers+40.0)")
    add("item","item_popularity_trend_24h","i.h24*(7.0)/(i.h168+7.0)")
    add("item","item_popularity_trend_6h","i.h6*(4.0)/(i.h24+4.0)")
    add("item","item_first_age_hours",f"(({cutoff})-i.first_time)/{HOUR_US}.0")
    add("item","item_last_age_hours",f"(({cutoff})-i.last_time)/{HOUR_US}.0")
    add("item","item_cold","i.events IS NULL","BOOLEAN")

    for field in ("events","distinct_items","favorites","messages",*(f"h{h}" for h in WINDOWS)):
        add("user",f"user_{field}",f"coalesce(u.{field},0)","UINTEGER")
    add("user","user_contact_propensity","(u.contact_items+2.0)/(u.distinct_items+40.0)")
    add("user","user_group_events","coalesce(ug.events,0)","UINTEGER")
    add("user","user_group_locations","coalesce(ug.locations,0)","UINTEGER")
    add("user","user_location_events","coalesce(ul.events,0)","UINTEGER")
    add("user","user_location_share","coalesce(ul.events,0)::DOUBLE/nullif(ug.events,0)")

    add("anchor","same_location","c.location_id=r.location_id","BOOLEAN")
    add("anchor","relative_popularity","ln(1+coalesce(i.events,0))-ln(1+coalesce(a.events,0))")
    add("anchor","relative_recent_popularity","ln(1+coalesce(i.h24,0))-ln(1+coalesce(a.h24,0))")
    add("anchor","anchor_view_age_hours",f"(({cutoff})-r.anchor_view_offset_us)/{HOUR_US}.0")
    add("anchor","anchor_cold","a.events IS NULL","BOOLEAN")
    add("context","group_candidate_count","ctx.eligible_items","UINTEGER")
    add("context","candidate_pool_count","count(*) OVER (PARTITION BY p.request_id)","USMALLINT")
    add("context","relative_fusion_position","p.rank::DOUBLE/count(*) OVER (PARTITION BY p.request_id)")
    return cols


def feature_schema() -> dict:
    return {name: {"group":group,"dtype":dtype}
            for name,(group,dtype,_) in feature_columns(0).items()}


def feature_query(cutoff: int) -> str:
    fields = ",\n".join(f"cast({expr} AS {dtype}) AS {name}"
                        for name,(_,dtype,expr) in feature_columns(cutoff).items())
    return f"""
        WITH post AS (
            SELECT p.request_id,p.candidate_item_id,
                count(*) FILTER(WHERE e.event_type='view') AS views,
                count(*) FILTER(WHERE e.event_type='favorite') AS favorites
            FROM feature_pool p JOIN requests r USING(request_id)
            JOIN user_events e ON e.user_id=r.user_id AND e.item_id=p.candidate_item_id
            WHERE e.event_type IN ('view','favorite') AND e.event_time_offset_us>r.anchor_view_offset_us
                AND e.event_time_offset_us<{int(cutoff)}
            GROUP BY p.request_id,p.candidate_item_id
        )
        SELECT p.request_id,p.candidate_item_id,{fields}
        FROM feature_pool p JOIN requests r USING(request_id)
        JOIN catalog c ON c.item_id=p.candidate_item_id
        LEFT JOIN request_context ctx USING(request_id)
        LEFT JOIN item_stats i ON i.item_id=p.candidate_item_id
        LEFT JOIN item_stats a ON a.item_id=r.anchor_item_id
        LEFT JOIN ui_stats ui ON ui.user_id=r.user_id AND ui.item_id=p.candidate_item_id
        LEFT JOIN buyer_stats u ON u.user_id=r.user_id
        LEFT JOIN buyer_groups ug ON ug.user_id=r.user_id AND ug.microcat_id=r.microcat_id AND ug.region_id=r.region_id
        LEFT JOIN buyer_locations ul ON ul.user_id=r.user_id AND ul.microcat_id=r.microcat_id
            AND ul.region_id=r.region_id AND ul.location_id=c.location_id
        LEFT JOIN post ON post.request_id=p.request_id AND post.candidate_item_id=p.candidate_item_id
        """
