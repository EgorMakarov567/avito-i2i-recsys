import hashlib
import json
from pathlib import Path

import duckdb

from src.eligibility import eligible_items
from src.retrieval import build_popularity, popularity_candidates, user_history
from src.retrieval_profile import profile


SOURCE_COLUMNS = """
    request_id VARCHAR,item_id INTEGER,source VARCHAR,rank BIGINT,score DOUBLE,
    raw_score DOUBLE,support BIGINT,neighbor_rank BIGINT,anchor_score DOUBLE,
    max_seed_score DOUBLE,sum_seed_score DOUBLE,seed_count BIGINT
"""


def create_sources(con: duckdb.DuckDBPyConnection):
    con.execute(f"CREATE OR REPLACE TABLE sources ({SOURCE_COLUMNS})")


def _save_baseline(con, cutoff: int, config: dict, limit: int):
    popularity_candidates(con, "recent", limit)
    user_history(con, cutoff, config, limit)
    con.execute("""
        INSERT INTO sources BY NAME SELECT request_id,item_id,'popularity' AS source,rank,score FROM popularity;
        INSERT INTO sources BY NAME SELECT request_id,item_id,'history' AS source,rank,score FROM personal;
        """)


def collaborative_sources(con, limit: int):
    possible = eligible_items(con, """
        WITH all_links AS (SELECT * FROM links UNION ALL SELECT * FROM cf_links),
        from_seeds AS (
            SELECT s.request_id,l.item_id,l.source,l.normalized_score,l.raw_score,
                l.support,l.neighbor_rank,s.seed_weight,s.is_anchor
            FROM seeds s JOIN all_links l ON s.item_id=l.seed_item_id
            WHERE s.is_anchor OR l.source='covisit'
        )
        SELECT request_id,item_id,source,normalized_score AS score,raw_score,support,neighbor_rank,
            normalized_score AS anchor_score,normalized_score AS max_seed_score,
            normalized_score AS sum_seed_score,1 AS seed_count
        FROM from_seeds WHERE is_anchor
        UNION ALL
        SELECT request_id,item_id,'multi',
            sum(round(1000000000.0*normalized_score*seed_weight)::BIGINT)/1000000000.0,
            sum(round(1000000.0*raw_score)::BIGINT)/1000000.0,
            max(support),min(neighbor_rank),max(normalized_score) FILTER (WHERE is_anchor),
            max(normalized_score),
            sum(round(1000000000.0*normalized_score*seed_weight)::BIGINT)/1000000000.0,count(*)
        FROM from_seeds WHERE source='covisit' GROUP BY request_id,item_id
        """)
    con.execute(f"""
        INSERT INTO sources BY NAME SELECT *,
            row_number() OVER (PARTITION BY request_id,source ORDER BY score DESC,item_id) AS rank
        FROM ({possible.sql_query()}) QUALIFY rank<={int(limit)}
        """)


def cold_candidates(con, quota: int):
    quota = int(quota)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE user_location AS
        SELECT e.user_id,c.microcat_id,c.region_id,c.location_id,count(*) AS n
        FROM user_events e JOIN catalog c USING(item_id)
        WHERE e.event_type IN ('view','favorite') AND c.region_id IS NOT NULL GROUP BY ALL;

        CREATE OR REPLACE TEMP TABLE preferred_locations AS
        WITH candidates AS (
            SELECT r.request_id,p.location_id,p.n
            FROM requests r JOIN user_location p USING(user_id,microcat_id,region_id)
            QUALIFY row_number() OVER (PARTITION BY r.request_id ORDER BY p.n DESC,p.location_id)<=2
        )
        SELECT s.request_id,s.location_id,max(s.n) AS interactions,
            max((s.location_id=r.location_id)::INT) AS matches_anchor,
            max(ln(1+s.n)+(s.location_id=r.location_id)::INT) AS score
        FROM (SELECT * FROM candidates UNION ALL
              SELECT r.request_id,r.location_id,coalesce(l.n,0) FROM requests r
              LEFT JOIN user_location l USING (user_id,microcat_id,region_id,location_id)
              WHERE r.region_id IS NOT NULL) s
        JOIN requests r USING (request_id) GROUP BY s.request_id,s.location_id;

        CREATE OR REPLACE TEMP TABLE cold_location_pool AS
        SELECT c.item_id,c.microcat_id,c.region_id,c.location_id
        FROM catalog c
        SEMI JOIN (SELECT DISTINCT r.microcat_id,r.region_id,p.location_id
                   FROM requests r JOIN preferred_locations p USING(request_id)) l
          USING (microcat_id,region_id,location_id)
        ANTI JOIN item_popularity p USING(item_id)
        QUALIFY row_number() OVER (PARTITION BY c.microcat_id,c.region_id,c.location_id
                    ORDER BY c.item_id)<={quota+1};
        """)
    possible = eligible_items(con, """
        SELECT r.request_id,c.item_id,l.score,l.interactions AS support,l.matches_anchor AS anchor_score
        FROM requests r JOIN preferred_locations l USING (request_id)
        JOIN cold_location_pool c ON r.microcat_id=c.microcat_id AND r.region_id=c.region_id
            AND l.location_id=c.location_id
        """)
    con.execute(f"""
        INSERT INTO sources BY NAME SELECT *, 'cold' AS source,
            row_number() OVER (PARTITION BY request_id ORDER BY score DESC,item_id) AS rank
        FROM ({possible.sql_query()}) QUALIFY rank<={quota}
        """)


def build_sources(con, cutoff: int, config: dict, baseline: dict) -> dict:
    limit = int(config["fusion"]["candidate_limit"])
    quota = int(config["fusion"]["cold_quota"])
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(Path(build_popularity.__code__.co_filename).read_bytes())
    cf_key = con.execute("SELECT cache_key FROM cf_run").fetchone()[0]
    key = hashlib.sha256(digest.digest() + json.dumps([limit, quota, cutoff, baseline, cf_key],
                         sort_keys=True).encode()).hexdigest()
    con.execute("CREATE TABLE IF NOT EXISTS sources_run (cache_key VARCHAR,result VARCHAR)")
    cached = con.execute("SELECT result FROM sources_run WHERE cache_key=?", [key]).fetchone()
    if cached:
        return json.loads(cached[0])

    con.execute("BEGIN")
    create_sources(con)
    _, pop_stats = profile(lambda: build_popularity(con, cutoff, baseline))
    _, baseline_stats = profile(lambda: _save_baseline(con, cutoff, baseline, limit))
    _, collab_stats = profile(lambda: collaborative_sources(con, limit))
    _, cold_stats = profile(lambda: cold_candidates(con, quota))
    con.execute("""
        CREATE OR REPLACE TABLE full_item_activity AS SELECT item_id,events FROM item_popularity;
        CREATE OR REPLACE TABLE eligible_group_sizes AS
        WITH sizes AS (
            SELECT c.microcat_id,c.region_id,count(*) AS raw
            FROM catalog c JOIN group_padding g USING (microcat_id,region_id) GROUP BY ALL
        )
        SELECT r.request_id,s.raw-coalesce(b.n,0)-(a.item_id IS NULL)::INT AS eligible_items
        FROM requests r LEFT JOIN sizes s USING (microcat_id,region_id)
        LEFT JOIN group_blocks b USING (user_id,microcat_id,region_id)
        LEFT JOIN blocked a ON a.user_id=r.user_id AND a.item_id=r.anchor_item_id;
        """)
    result = {"popularity_index": pop_stats, "baseline_candidates": baseline_stats,
              "collaborative_candidates": collab_stats, "cold_candidates": cold_stats,
              "counts": dict(con.execute("SELECT source,count(*) FROM sources GROUP BY source").fetchall())}
    con.execute("DELETE FROM sources_run")
    con.execute("INSERT INTO sources_run VALUES (?,?)", [key, json.dumps(result)])
    con.execute("COMMIT")
    return result
