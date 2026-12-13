import duckdb

from src.temporal import HOUR_US


def build_seeds(con: duckdb.DuckDBPyConnection, cutoff: int, settings: dict) -> None:
    limit = int(settings["seed_limit"])
    half_life = settings["seed_half_life_hours"] * HOUR_US
    favorite_limit = int(settings.get("seed_favorite_limit", 0))
    favorite_since = int(cutoff - settings.get("seed_favorite_lookback_hours", 168) * HOUR_US)
    con.execute(f"""
        CREATE OR REPLACE TABLE seeds AS
        WITH interests AS (
            SELECT e.user_id,e.item_id,c.microcat_id,c.region_id,
                max(e.event_time_offset_us) AS latest,
                max(e.event_time_offset_us) FILTER (WHERE e.event_type='favorite') AS latest_favorite
            FROM user_events e JOIN catalog c USING (item_id)
            WHERE e.event_type IN ('view','favorite') AND c.region_id IS NOT NULL
                AND e.event_time_offset_us<{int(cutoff)} GROUP BY ALL
        ), choices AS (
            SELECT r.request_id,i.item_id,i.latest,i.latest_favorite,
                i.latest_favorite>={favorite_since} AND row_number() OVER (
                    PARTITION BY r.request_id ORDER BY i.latest_favorite DESC NULLS LAST,i.item_id
                )<={favorite_limit} AS reserved
            FROM requests r JOIN interests i USING (user_id,microcat_id,region_id)
            WHERE i.item_id<>r.anchor_item_id
        ), ranked AS (
            SELECT request_id,item_id,
                CASE WHEN reserved THEN 1.5*pow(2,(latest_favorite-({int(cutoff)}))/{float(half_life)})
                    ELSE pow(2,(latest-({int(cutoff)}))/{float(half_life)}) END AS seed_weight
            FROM choices QUALIFY row_number() OVER (PARTITION BY request_id
                ORDER BY coalesce(reserved,false) DESC,latest DESC,item_id)<{limit}
        )
        SELECT request_id,anchor_item_id AS item_id,1.0 AS seed_weight,true AS is_anchor
        FROM requests WHERE region_id IS NOT NULL
        UNION ALL SELECT request_id,item_id,seed_weight,false FROM ranked;

        CREATE OR REPLACE TABLE seed_items AS SELECT DISTINCT item_id FROM seeds;
        """)


def build_event_index(
    con: duckdb.DuckDBPyConnection, cutoff: int, settings: dict, buyer_modulo: int = 1,
) -> None:
    weights = tuple(int(w) for w in settings["event_weights"])
    con.execute(f"""
        CREATE OR REPLACE TABLE graph_events AS
        SELECT h.*,c.microcat_id,c.region_id,CAST(hash(c.microcat_id,c.region_id)%8 AS UTINYINT) AS bucket
        FROM (
            SELECT DISTINCT user_id,item_id,event_type,event_time_offset_us
            FROM past WHERE event_time_offset_us<{int(cutoff)}
                AND event_type IN ('view','favorite','first_text_message')
                AND hash(user_id)%{int(buyer_modulo)}=0
        ) h JOIN catalog c USING (item_id)
        WHERE c.region_id IS NOT NULL
        QUALIFY row_number() OVER (PARTITION BY user_id
            ORDER BY event_time_offset_us DESC,item_id,event_type)<={int(settings["events_per_buyer"])}
        ORDER BY bucket
        """)
    con.execute(f"""
        CREATE OR REPLACE TABLE graph_activity AS
        SELECT item_id,count(*) AS events,
            count(*) FILTER (WHERE event_type='view') AS views,
            count(*) FILTER (WHERE event_type='first_text_message') AS messages
        FROM graph_events GROUP BY item_id;

        CREATE OR REPLACE TABLE weighted_events AS
        SELECT *,CASE event_type WHEN 'view' THEN {weights[0]} WHEN 'favorite' THEN {weights[1]}
                 ELSE {weights[2]} END AS weight FROM graph_events ORDER BY bucket;
        """)


def build_links(con: duckdb.DuckDBPyConnection, settings: dict) -> int:
    window = int(settings["covisit_hours"]*HOUR_US)
    short_window = int(settings.get("covisit_short_hours", settings["covisit_hours"])*HOUR_US)
    directed = int(settings["transition_hours"]*HOUR_US)
    smooth = float(settings["support_smoothing"])
    limit = int(settings["neighbor_limit"])
    con.execute("""
        CREATE OR REPLACE TABLE link_seed_events AS
        SELECT e.* FROM weighted_events e SEMI JOIN seed_items s USING (item_id) ORDER BY bucket;
        CREATE OR REPLACE TABLE links (
            source VARCHAR,seed_item_id INTEGER,item_id INTEGER,raw_score DOUBLE,
            normalized_score DOUBLE,support BIGINT,neighbor_rank BIGINT
        );
        """)
    total_pairs = 0
    for bucket in range(8):
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE pair_contributions AS
            SELECT s.item_id AS seed_item_id,h.item_id,s.user_id,
                max(CASE WHEN abs(h.event_time_offset_us-s.event_time_offset_us)<={window}
                    THEN round(s.weight*h.weight*1000000.0*
                       pow(2,-abs(h.event_time_offset_us-s.event_time_offset_us)/{window}))::BIGINT END) AS covisit,
                max(CASE WHEN abs(h.event_time_offset_us-s.event_time_offset_us)<={short_window}
                    THEN round(s.weight*h.weight*1000000.0*
                       pow(2,-abs(h.event_time_offset_us-s.event_time_offset_us)/{short_window}))::BIGINT END) AS short,
                bool_or(s.event_type='view' AND h.event_type='view'
                    AND abs(h.event_time_offset_us-s.event_time_offset_us)<={window}) AS vv,
                max(CASE WHEN s.event_type='view' AND h.event_type='first_text_message'
                    AND h.event_time_offset_us>s.event_time_offset_us
                    AND h.event_time_offset_us-s.event_time_offset_us<={directed}
                    THEN round(1000000.0*pow(2,-(h.event_time_offset_us-s.event_time_offset_us)/{directed}))::BIGINT
                    END) AS transition
            FROM (SELECT * FROM link_seed_events WHERE bucket={bucket}) s
            JOIN (SELECT * FROM weighted_events WHERE bucket={bucket}) h
                USING (user_id,microcat_id,region_id)
            WHERE s.item_id<>h.item_id
              AND h.event_time_offset_us BETWEEN s.event_time_offset_us-{max(window,short_window)}
                  AND s.event_time_offset_us+{max(window,short_window,directed)}
              AND (abs(h.event_time_offset_us-s.event_time_offset_us)<={max(window,short_window)}
                   OR (s.event_type='view' AND h.event_type='first_text_message'
                      AND h.event_time_offset_us>s.event_time_offset_us
                      AND h.event_time_offset_us-s.event_time_offset_us<={directed}))
            GROUP BY s.item_id,h.item_id,s.user_id
            """)
        total_pairs += con.execute("SELECT count(*) FROM pair_contributions").fetchone()[0]
        con.execute(f"""
            INSERT INTO links
            WITH stats AS (
                SELECT seed_item_id,item_id,sum(covisit)/1000000.0 AS covisit,count(covisit) AS covisit_n,
                    sum(short)/1000000.0 AS short,count(short) AS short_n,
                    count(*) FILTER (WHERE vv) AS vv,
                    sum(transition)/1000000.0 AS transition,count(transition) AS transition_n
                FROM pair_contributions GROUP BY ALL
            ), scores AS (
                SELECT m.source,p.seed_item_id,p.item_id,m.raw_score,m.support,
                    m.raw_score/sqrt(m.source_pop::DOUBLE*m.target_pop) *
                      (m.support::DOUBLE/(m.support+{smooth})) AS normalized_score
                FROM stats p JOIN graph_activity a ON p.seed_item_id=a.item_id
                JOIN graph_activity b ON p.item_id=b.item_id,
                LATERAL (VALUES ('covisit',p.covisit,p.covisit_n,a.events,b.events),
                    ('covisit_short',p.short,p.short_n,a.events,b.events),
                    ('view_view',p.vv,p.vv,a.views,b.views),
                    ('transition',p.transition,p.transition_n,a.views,b.messages))
                    m(source,raw_score,support,source_pop,target_pop)
                WHERE m.support>0
            )
            SELECT source,seed_item_id,item_id,raw_score,normalized_score,support,
                row_number() OVER (PARTITION BY source,seed_item_id
                    ORDER BY normalized_score DESC,support DESC,item_id) AS neighbor_rank
            FROM scores QUALIFY neighbor_rank<={limit}
            """)
    con.execute("DROP TABLE pair_contributions; DROP TABLE link_seed_events; DROP TABLE weighted_events")
    return total_pairs
