from pathlib import Path
from time import perf_counter

import duckdb

from src.data import validate_data


def rows(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict]:
    cursor = con.execute(sql)
    columns = [column[0] for column in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def distribution(con: duckdb.DuckDBPyConnection, table: str, column: str) -> dict:
    return rows(con, f"""SELECT count(*) AS count, min({column}) AS min,
        avg({column}) AS mean, max({column}) AS max,
        quantile_disc({column}, [0.25,0.5,0.75,0.9,0.95,0.99]) AS quantiles,
        avg(({column} <= 1)::INT) AS fraction_le_1,
        avg(({column} <= 2)::INT) AS fraction_le_2,
        avg(({column} <= 5)::INT) AS fraction_le_5,
        avg(({column} <= 10)::INT) AS fraction_le_10 FROM {table}""")[0]


def analyze(con: duckdb.DuckDBPyConnection, directory: Path) -> dict:
    started = perf_counter()
    result = {"files": validate_data(con, directory)}
    print("Validated input contract", flush=True)
    result["events"] = rows(con, "SELECT event_type, count(*) AS count FROM history GROUP BY event_type ORDER BY event_type")
    result["days"] = rows(con, """SELECT floor(event_time_offset_us / 86400000000.0)::INT AS offset_day,
        event_type, count(*) AS count FROM history GROUP BY ALL ORDER BY ALL""")
    # One row per distinct user-item pair; repeated views do not inflate ALS degrees.
    con.execute("""CREATE OR REPLACE TABLE pairs AS SELECT user_id,item_id,count(*) AS events,
        count(*) FILTER (WHERE event_type='view') AS views,
        min(event_time_offset_us) FILTER (WHERE event_type='view') AS first_view,
        min(event_time_offset_us) FILTER (WHERE event_type='favorite') AS first_favorite,
        min(event_time_offset_us) FILTER (WHERE event_type='first_text_message') AS first_message
        FROM history GROUP BY user_id,item_id""")
    print("Aggregated distinct user-item pairs", flush=True)
    con.execute("CREATE OR REPLACE TABLE users AS SELECT user_id,count(*) AS degree,sum(events) AS events FROM pairs GROUP BY user_id")
    con.execute("CREATE OR REPLACE TABLE items AS SELECT item_id,count(*) AS degree,sum(events) AS events FROM pairs GROUP BY item_id")
    n_users = con.execute("SELECT count(*) FROM users").fetchone()[0]
    n_items = con.execute("SELECT count(*) FROM items").fetchone()[0]
    nnz = con.execute("SELECT count(*) FROM pairs").fetchone()[0]
    result["interactions"] = {
        "users": n_users, "items": n_items, "unique_pairs": nnz,
        "density": nnz / (n_users * n_items), "sparsity": 1 - nnz / (n_users * n_items),
        "unique_items_per_user": distribution(con, "users", "degree"),
        "unique_users_per_item": distribution(con, "items", "degree"),
        "events_per_user": distribution(con, "users", "events"),
        "events_per_item": distribution(con, "items", "events"),
        "repeated_views_fraction": con.execute("SELECT sum(greatest(views-1,0))::DOUBLE / nullif(sum(views),0) FROM pairs").fetchone()[0],
    }
    result["interactions"]["catalog_unique_users_per_item_including_zero"] = distribution(
        con, "(SELECT coalesce(i.degree,0) AS degree FROM catalog c LEFT JOIN items i USING(item_id))", "degree")
    result["interactions"]["unbounded_user_pair_expansions"] = con.execute(
        "SELECT sum(degree::HUGEINT*(degree-1)/2)::DOUBLE FROM users").fetchone()[0]
    result["transitions"] = rows(con, """SELECT
        count(*) FILTER (WHERE first_message >= first_view) AS view_message_pairs,
        quantile_disc((first_message-first_view)/1000000.0, [0.5,0.9,0.99])
            FILTER (WHERE first_message >= first_view) AS first_view_to_first_message_seconds,
        quantile_disc((first_favorite-first_view)/1000000.0, [0.5,0.9,0.99])
            FILTER (WHERE first_favorite >= first_view) AS first_view_to_first_favorite_seconds,
        quantile_disc((first_message-first_favorite)/1000000.0, [0.5,0.9,0.99])
            FILTER (WHERE first_message >= first_favorite) AS first_favorite_to_first_message_seconds
        FROM pairs""")[0]
    con.execute("CREATE OR REPLACE TABLE groups AS SELECT microcat_id,region_id,count(*) AS size FROM catalog GROUP BY ALL")
    result["catalog"] = rows(con, """SELECT count(DISTINCT microcat_id) AS microcategories,
        count(DISTINCT region_id) AS regions,count(DISTINCT location_id) AS locations FROM catalog""")[0]
    result["catalog"]["groups"] = distribution(con, "groups", "size")
    result["catalog"]["largest_group_sizes"] = [x[0] for x in con.execute("SELECT size FROM groups ORDER BY size DESC LIMIT 10").fetchall()]
    result["catalog"]["explicit_activity_column"] = any("active" in x.lower() for x in result["files"]["catalog"]["schema"])
    result["coverage"] = rows(con, """SELECT
        avg((i.item_id IS NOT NULL)::INT) AS catalog_history_fraction,
        count(*) FILTER (WHERE i.item_id IS NULL) AS catalog_cold_items
        FROM catalog c LEFT JOIN items i USING(item_id)""")[0]
    result["coverage"]["history_items_in_catalog"] = con.execute("SELECT count(*) FROM items JOIN catalog USING(item_id)").fetchone()[0]
    result["metadata_mismatches"] = rows(con, """SELECT count(*) AS joined_events,
        count(*) FILTER (WHERE h.microcat_id <> c.microcat_id) AS microcategory,
        count(*) FILTER (WHERE h.region_id IS DISTINCT FROM c.region_id) AS region,
        count(*) FILTER (WHERE (h.region_id IS NULL) <> (c.region_id IS NULL)) AS region_one_missing,
        count(*) FILTER (WHERE h.location_id <> c.location_id) AS location
        FROM history h JOIN catalog c USING(item_id)""")[0]
    # Membership joins avoid materializing request x candidate cartesian products.
    con.execute("""CREATE OR REPLACE TABLE blocked AS
        SELECT p.user_id,c.microcat_id,c.region_id,count(*) AS blocked_count
        FROM pairs p JOIN catalog c USING(item_id) WHERE p.first_message IS NOT NULL GROUP BY ALL""")
    con.execute("""CREATE OR REPLACE TABLE request_stats AS SELECT r.*,
        u.user_id IS NOT NULL AS user_known, i.item_id IS NOT NULL AS anchor_known,
        c.item_id IS NOT NULL AS anchor_in_catalog,
        CASE WHEN c.item_id IS NULL OR c.region_id IS NULL THEN NULL ELSE
          g.size - coalesce(b.blocked_count,0) -
          CASE WHEN p.first_message IS NULL THEN 1 ELSE 0 END END AS eligible,
        g.size AS group_size
        FROM requests r LEFT JOIN users u USING(user_id)
        LEFT JOIN items i ON r.anchor_item_id=i.item_id
        LEFT JOIN catalog c ON r.anchor_item_id=c.item_id
        LEFT JOIN groups g ON c.microcat_id=g.microcat_id AND c.region_id=g.region_id
        LEFT JOIN blocked b ON r.user_id=b.user_id AND c.microcat_id=b.microcat_id AND c.region_id=b.region_id
        LEFT JOIN pairs p ON r.user_id=p.user_id AND r.anchor_item_id=p.item_id""")
    result["requests"] = rows(con, """SELECT count(*) AS count,
        count(DISTINCT user_id) AS unique_users,count(DISTINCT anchor_item_id) AS unique_anchors,
        avg(user_known::INT) AS request_user_coverage,avg(anchor_known::INT) AS request_anchor_coverage,
        avg(anchor_in_catalog::INT) AS anchor_catalog_coverage,
        count(*) FILTER (WHERE eligible IS NULL) AS unresolved_candidate_counts,
        avg((eligible<10)::INT) AS fraction_under_10_resolved,
        avg((eligible=0)::INT) AS fraction_zero_resolved,
        min(anchor_view_offset_us) AS anchor_time_min,max(anchor_view_offset_us) AS anchor_time_max
        FROM request_stats""")[0]
    result["requests"]["unique_user_coverage"] = con.execute("SELECT avg((u.user_id IS NOT NULL)::INT) FROM (SELECT DISTINCT user_id FROM requests) r LEFT JOIN users u USING(user_id)").fetchone()[0]
    result["requests"]["unique_anchor_coverage"] = con.execute("SELECT avg((i.item_id IS NOT NULL)::INT) FROM (SELECT DISTINCT anchor_item_id FROM requests) r LEFT JOIN items i ON r.anchor_item_id=i.item_id").fetchone()[0]
    result["requests"]["eligible"] = distribution(con, "(SELECT eligible FROM request_stats WHERE eligible IS NOT NULL)", "eligible")
    result["requests"]["group_size"] = distribution(con, "request_stats", "group_size")
    result["requests"]["per_user"] = distribution(con, "(SELECT count(*) AS n FROM requests GROUP BY user_id)", "n")
    result["requests"]["anchor_time"] = distribution(con, "requests", "anchor_view_offset_us")
    result["requests"]["exact_anchor_views_found"] = con.execute("""SELECT count(*) FROM requests r WHERE EXISTS
        (SELECT 1 FROM history h WHERE h.user_id=r.user_id AND h.item_id=r.anchor_item_id
        AND h.event_type='view' AND h.event_time_offset_us=r.anchor_view_offset_us)""").fetchone()[0]
    # Deterministic 1% user sample keeps complete event rows within selected users.
    result["history_duplicate_sample"] = rows(con, """SELECT count(*) AS rows,
        count(*)-count(DISTINCT (user_id,item_id,event_type,event_time_offset_us,microcat_id,location_id,region_id)) AS duplicate_rows
        FROM history WHERE hash(user_id)%100=0""")[0]
    result["history_duplicate_sample"]["method"] = "DuckDB hash(user_id) % 100 = 0; not an estimate of the full duplicate count"
    index_bytes = 4 if max(n_users, n_items, nnz) < 2**31 else 8
    result["memory"] = {
        "index_bytes": index_bytes,
        "csr_float32_bytes": nnz * (4 + index_bytes) + (n_users + 1) * index_bytes,
        "csr_transpose_bytes": nnz * (4 + index_bytes) + (n_items + 1) * index_bytes,
        "als_float32_embeddings_bytes": {str(d): (n_users+n_items)*d*4 for d in (32,64,128)},
        "largest_group_float32_vectors_bytes": {str(d): result["catalog"]["groups"]["max"]*d*4 for d in (32,64,128)},
        "exact_search_multiply_adds_per_request": {
            str(d): result["requests"]["group_size"]["mean"]*d
            if result["requests"]["group_size"]["mean"] is not None else None for d in (32,64,128)},
    }
    extra = directory / "requests_extra.parquet"
    if extra.exists():
        result["requests_extra"] = rows(con, f"SELECT num_rows,num_row_groups FROM parquet_file_metadata('{extra.resolve().as_posix()}')")[0]
        result["requests_extra"]["schema"] = rows(con, f"DESCRIBE SELECT * FROM read_parquet('{extra.resolve().as_posix()}')")
        result["requests_extra"]["main_requests_missing"] = con.execute(f"""SELECT count(*) FROM requests r WHERE NOT EXISTS
            (SELECT 1 FROM read_parquet('{extra.resolve().as_posix()}') e WHERE r.request_id=e.request_id
            AND r.user_id=e.user_id AND r.anchor_item_id=e.anchor_item_id AND r.anchor_view_offset_us=e.anchor_view_offset_us)""").fetchone()[0]
    result["elapsed_seconds"] = perf_counter() - started
    print(f"EDA complete in {result['elapsed_seconds']:.1f}s", flush=True)
    return result
