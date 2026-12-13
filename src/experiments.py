import csv
import hashlib
import re
from pathlib import Path
from time import perf_counter

import duckdb

from src.eligibility import eligible_items
from src.metrics import evaluate
from src.retrieval import POPULARITY, build_popularity, fuse, popularity_candidates, user_history


LIMIT = 100
TABLES = {"popularity": "popularity", "history": "personal", "fusion": "fusion", "priority": "fusion"}


def _measure(con: duckdb.DuckDBPyConnection, source: str) -> dict:
    cursor = con.execute(f"""
        WITH predicted AS (
            SELECT request_id,list(item_id ORDER BY rank) AS items FROM {TABLES[source]} GROUP BY request_id
        ), truth AS (
            SELECT request_id,list(item_id ORDER BY item_id) AS items FROM targets GROUP BY request_id
        )
        SELECT coalesce(p.items,[]),coalesce(t.items,[]) FROM requests r
        LEFT JOIN predicted p USING (request_id) LEFT JOIN truth t USING (request_id)
        ORDER BY r.request_id
        """)

    def batches():
        while batch := cursor.fetchmany(2048):
            yield from batch

    return evaluate(batches())


def _selection_key(metrics: dict) -> tuple[float, float, float]:
    return metrics["all"]["ndcg_at_10"], metrics["all"]["recall_at_100"], metrics["candidate_coverage"]


def validate_variants(con: duckdb.DuckDBPyConnection, cutoff: int, settings: dict, work: Path) -> dict:
    if not con.execute("SELECT EXISTS (SELECT 1 FROM targets)").fetchone()[0]:
        raise ValueError("Validation requires at least one request with an eligible target")
    started = perf_counter()
    build_popularity(con, cutoff, settings)
    shared = perf_counter()-started
    results = {}
    for mode in POPULARITY:
        started = perf_counter()
        popularity_candidates(con, mode, LIMIT)
        results[mode] = {"ranking_seconds": perf_counter()-started, **_measure(con, "popularity")}
        print(f"validation {mode} complete", flush=True)
    pop = max(POPULARITY, key=lambda mode: _selection_key(results[mode]))
    started = perf_counter()
    user_history(con, cutoff, settings, LIMIT)
    results["history"] = {"ranking_seconds": perf_counter()-started, **_measure(con, "history")}
    if pop != POPULARITY[-1]:
        popularity_candidates(con, pop, LIMIT)
    combined_seconds = results[pop]["ranking_seconds"] + results["history"]["ranking_seconds"]
    for mode in ("fusion", "priority"):
        started = perf_counter()
        fuse(con, settings["rrf_k"], LIMIT, history_first=(mode == "priority"))
        results[mode] = {"ranking_seconds": combined_seconds + perf_counter()-started, **_measure(con, mode)}
        con.execute("COPY fusion TO ? (FORMAT PARQUET)", [str(work / f"validation_{mode}.parquet")])
    winner = max(results, key=lambda mode: _selection_key(results[mode]))
    return {"results": results, "best_popularity": pop, "winner": winner, "popularity_aggregation_seconds": shared}


def rank_selected(con: duckdb.DuckDBPyConnection, cutoff: int, settings: dict, selection: dict) -> str:
    winner = selection["winner"]
    if winner != "history":
        build_popularity(con, cutoff, settings)
        popularity_candidates(con, selection["best_popularity"], LIMIT)
    if winner in ("history", "fusion", "priority"):
        user_history(con, cutoff, settings, LIMIT)
    if winner in ("fusion", "priority"):
        fuse(con, settings["rrf_k"], LIMIT, history_first=(winner == "priority"))
    return winner if winner in TABLES else "popularity"


def evaluate_selected(con: duckdb.DuckDBPyConnection, source: str) -> dict:
    return _measure(con, source)


def diagnostics(con: duckdb.DuckDBPyConnection) -> dict:
    cursor = con.execute("""
        WITH labels AS (
            SELECT t.*,r.user_id FROM targets t JOIN requests r USING (request_id)
        ), past_user AS (
            SELECT e.user_id,e.item_id,bool_or(event_type='view') AS viewed,
                bool_or(event_type='favorite') AS favorite
            FROM user_events e SEMI JOIN labels l USING (user_id,item_id) GROUP BY ALL
        )
        SELECT count(*) AS target_pairs, count(*) FILTER (WHERE viewed) AS already_viewed,
            count(*) FILTER (WHERE favorite) AS already_favorited,
            count(*) FILTER (WHERE p.events IS NULL) AS no_item_history,
            count(*) FILTER (WHERE coalesce(p.events,0) BETWEEN 1 AND 5) AS item_with_1_to_5_events,
            count(DISTINCT l.request_id) FILTER (WHERE h.item_id IS NOT NULL) AS history_hit_at_100_requests
        FROM labels l LEFT JOIN past_user u USING(user_id,item_id)
        LEFT JOIN item_popularity p USING(item_id)
        LEFT JOIN personal h USING(request_id,item_id)
        """)
    result = dict(zip([col[0] for col in cursor.description], cursor.fetchone()))
    cursor = con.execute("""
        WITH sizes AS (
            SELECT c.microcat_id,c.region_id,count(*) AS raw
            FROM catalog c JOIN group_padding g USING (microcat_id,region_id) GROUP BY ALL
        ), per_request AS (
            SELECT s.raw, s.raw-coalesce(b.n,0)-(a.item_id IS NULL)::INT AS eligible
            FROM requests r LEFT JOIN sizes s USING (microcat_id,region_id)
            LEFT JOIN group_blocks b USING (user_id,microcat_id,region_id)
            LEFT JOIN blocked a ON a.user_id=r.user_id AND a.item_id=r.anchor_item_id
        )
        SELECT count(raw) AS resolved, count(*) FILTER (WHERE eligible<10) AS fewer_than_10,
            count(*) FILTER (WHERE eligible=0) AS zero_eligible,
            quantile_disc(raw,[0.25,0.5,0.75,0.9,0.95,0.99]) AS raw_quantiles,
            quantile_disc(eligible,[0.25,0.5,0.75,0.9,0.95,0.99]) AS eligible_quantiles,
            max(eligible) AS max_eligible FROM per_request
        """)
    result["request_groups"] = dict(zip([col[0] for col in cursor.description], cursor.fetchone()))
    return result


def write_submission(con: duckdb.DuckDBPyConnection, source: str, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    cursor = con.execute(f"""
        WITH top AS (
            SELECT request_id,string_agg(item_id::VARCHAR,' ' ORDER BY rank) AS item_ids
            FROM {TABLES[source]} WHERE rank<=10 GROUP BY request_id
        )
        SELECT r.request_id,coalesce(t.item_ids,'') FROM requests r
        LEFT JOIN top t USING(request_id) ORDER BY r.request_id
        """)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("request_id", "item_ids"))
        while batch := cursor.fetchmany(2048):
            writer.writerows(batch)
    return check_submission(con, path)


def check_submission(con: duckdb.DuckDBPyConnection, path: Path, *, max_bytes: int = 5_000_000) -> dict:
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(f"{path.name} exceeds {max_bytes:,} bytes")
    ids, lengths = set(), []
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file, strict=True)
        if next(reader, None) != ["request_id", "item_ids"]:
            raise ValueError("Invalid UTF-8 CSV header")
        for request_id, item_ids in reader:
            items = item_ids.split(" ") if item_ids else []
            if request_id in ids or len(items) > 10 or len(set(items)) != len(items):
                raise ValueError("Duplicate request, duplicate item or list longer than 10")
            if any(not re.fullmatch(r"0|-?[1-9][0-9]*", item) for item in items):
                raise ValueError("Malformed item ID")
            ids.add(request_id)
            lengths.append(len(items))
    expected = con.execute("SELECT request_id FROM public_requests").fetchall()
    if len(ids) != len(expected) or ids != {row[0] for row in expected}:
        raise ValueError("Request IDs differ from the main public requests")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE submitted AS
        SELECT request_id,unnest(string_split(item_ids,' '))::BIGINT AS item_id
        FROM read_csv(?, header=true, columns={'request_id':'VARCHAR','item_ids':'VARCHAR'})
        WHERE item_ids IS NOT NULL AND item_ids<>''
        """, [str(path)])
    allowed_count = eligible_items(con, "SELECT * FROM submitted").count("*").fetchall()[0][0]
    if allowed_count != sum(lengths):
        raise ValueError("Ineligible recommendations in answer.csv")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return {"requests": len(ids), "recommendations": sum(lengths), "min_length": min(lengths, default=0),
            "max_length": max(lengths, default=0), "empty_requests": lengths.count(0),
            "short_requests": sum(length < 10 for length in lengths), "file_bytes": size,
            "encoding": "UTF-8", "sha256": digest}
