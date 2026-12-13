import argparse
import hashlib
import json
import re
import tomllib
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import duckdb
import psutil

from src.collaborative import build_event_index, build_links, build_seeds
from src.item_cf import build_cf
from src.retrieval_experiments import build_fixed_pool, run_experiments, save_json
from src.temporal import HOUR_US


def validation_path(explicit: Path | None) -> Path:
    if explicit:
        return explicit
    matches = sorted(Path("artifacts/baseline").glob("*/validation/slice.duckdb"))
    if len(matches) != 1:
        raise ValueError("Provide the original validation cache with --validation-db")
    return matches[0]


def configure(con, args, work):
    con.execute("SET memory_limit=?", [args.memory_limit])
    con.execute("SET threads=?", [args.threads])
    con.execute("SET preserve_insertion_order=false")
    con.execute("SET temp_directory=?", [str(work / "spill")])
    con.execute("SET max_temp_directory_size='32GB'")


def open_validation(con, path: Path, pilot: bool):
    quoted = path.resolve().as_posix().replace("'", "''")
    con.execute(f"ATTACH '{quoted}' AS validation (READ_ONLY)")
    for name in ("catalog", "past", "targets", "blocked", "user_events"):
        con.execute(f"CREATE OR REPLACE TEMP VIEW {name} AS SELECT * FROM validation.main.{name}")
    sample = "ORDER BY hash(request_id,42),request_id LIMIT 1200" if pilot else ""
    con.execute(f"CREATE TEMP VIEW requests AS SELECT * FROM validation.main.requests {sample}")


def validation_inputs(validation: Path, cutoff: int, expected_ids: str) -> list[Path]:
    with duckdb.connect(str(validation), read_only=True) as con:
        views = dict(con.execute("""
            SELECT view_name,sql FROM duckdb_views()
            WHERE view_name IN ('past','catalog','history') AND schema_name='main'
            """).fetchall())
        actual = re.search(r"event_time_offset_us\s*<\s*(-?\d+)\b", views.get("past",""))
        if actual is None or int(actual[1]) != cutoff:
            raise ValueError("Cache cutoff differs from the original validation cutoff")
        sha = con.execute("SELECT sha256(string_agg(request_id,',' ORDER BY request_id)) FROM requests").fetchone()[0]
        if sha != expected_ids:
            raise ValueError("Request IDs differ from the original validation split")
    paths = []
    for name in ("catalog", "history"):
        match = re.search(r"read_parquet\('((?:''|[^'])+)'\)", views.get(name,""), re.IGNORECASE)
        if match is None:
            raise ValueError(f"Cannot identify the Parquet input for {name}")
        path = Path(match[1].replace("''","'"))
        if path.stat().st_mtime_ns > validation.stat().st_mtime_ns:
            raise ValueError(f"{name} Parquet is newer than the validation cache")
        paths.append(path)
    return paths


def work_directory(args, validation, settings, cutoff, files):
    stat = validation.stat()
    versions = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    key = hashlib.sha256(json.dumps([
        duckdb.__version__, cutoff, str(validation.resolve()), stat.st_size, stat.st_mtime_ns,
        {name: value for name, value in settings.items() if not name.startswith("bm25_")}, args.pilot, versions,
    ], sort_keys=True).encode())
    key.update(Path(build_links.__code__.co_filename).read_bytes())
    work = args.work_dir / key.hexdigest()[:16]
    work.mkdir(parents=True, exist_ok=True)
    return work


def graph(con, args, settings, cutoff):
    count = con.execute("SELECT count(*) FROM requests").fetchone()[0]
    if count != (1200 if args.pilot else getattr(args, "expected_requests", 50000)):
        raise ValueError(f"Unexpected validation request count {count}")
    if con.execute("SELECT count(*) FROM duckdb_tables() WHERE table_name='graph_run'").fetchone()[0]:
        return json.loads(con.execute("SELECT result FROM graph_run").fetchone()[0])
    con.execute("BEGIN")
    started = perf_counter()
    build_seeds(con, cutoff, settings)
    seed_seconds = perf_counter()-started
    started = perf_counter()
    build_event_index(con, cutoff, settings, 50 if args.pilot else 1)
    event_seconds = perf_counter()-started
    print(f"Event index ready in {event_seconds:.1f}s", flush=True)
    started = perf_counter()
    pairs = build_links(con, settings)
    link_seconds = perf_counter()-started
    sizes = dict(con.execute("SELECT source,count(*) FROM links GROUP BY source").fetchall())
    result = {
        "requests": count, "seeds": con.execute("SELECT count(*) FROM seed_items").fetchone()[0],
        "events": con.execute("SELECT count(*) FROM graph_events").fetchone()[0],
        "pair_user_rows": pairs, "neighbors": sizes,
        "seed_seconds": seed_seconds, "event_seconds": event_seconds, "link_seconds": link_seconds,
    }
    con.execute("CREATE TABLE graph_run AS SELECT ? AS result", [json.dumps(result)])
    con.execute("COMMIT")
    return result


def cf_index(con, settings):
    digest = hashlib.sha256(Path(build_cf.__code__.co_filename).read_bytes())
    digest.update(json.dumps(settings, sort_keys=True).encode())
    key = digest.hexdigest()
    con.execute("CREATE TABLE IF NOT EXISTS cf_run (cache_key VARCHAR,result VARCHAR)")
    cached = con.execute("SELECT result FROM cf_run WHERE cache_key=?", [key]).fetchone()
    if cached:
        return json.loads(cached[0])
    started = perf_counter()
    con.execute("BEGIN")
    pairs = build_cf(con, settings)
    stats = {"pair_rows": pairs, "seconds": perf_counter()-started,
             "neighbors": dict(con.execute("SELECT source,count(*) FROM cf_links GROUP BY source").fetchall())}
    con.execute("DELETE FROM cf_run")
    con.execute("INSERT INTO cf_run VALUES (?,?)", [key, json.dumps(stats)])
    con.execute("COMMIT")
    return stats


def main():
    parser = argparse.ArgumentParser(description="Build collaborative neighbors on the fixed validation slice")
    parser.add_argument("--config", type=Path, default=Path("configs/retrieval.toml"))
    parser.add_argument("--validation-db", type=Path)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/retrieval"))
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--graph-only", action="store_true")
    parser.add_argument("--cf-only", action="store_true")
    parser.add_argument("--sources-only", action="store_true")
    parser.add_argument("--final-config", type=Path, help="Build only the frozen candidate pool")
    args = parser.parse_args()
    if args.final_config and (args.pilot or args.graph_only or args.cf_only or args.sources_only):
        parser.error("--final-config requires complete candidate generation")
    selection = None
    if args.final_config:
        with args.final_config.open("rb") as file:
            fixed = tomllib.load(file)
        selection = fixed["retrieval"]
        args.expected_requests = fixed["reference"]["validation_requests"]
    validation = validation_path(args.validation_db)
    with args.config.open("rb") as file:
        config = tomllib.load(file)
    with Path("configs/baseline.toml").open("rb") as file:
        baseline = tomllib.load(file)
    temporal = baseline["temporal"]
    cutoff = temporal["cutoff_us"]-HOUR_US*temporal["hours_before_cutoff"]["validation"]
    inputs = validation_inputs(validation, cutoff, config["validation"]["request_ids_sha256"])
    work = work_directory(args, validation, config["index"], cutoff, inputs)
    print(f"Work directory {work}", flush=True)
    process = psutil.Process()
    peak = process.memory_info().rss
    available = psutil.virtual_memory().available
    print(f"Available RAM {available/2**30:.2f} GiB", flush=True)
    stop = Event()

    def monitor():
        nonlocal peak
        while not stop.wait(0.1):
            peak = max(peak, process.memory_info().rss)

    thread = Thread(target=monitor)
    thread.start()
    started = perf_counter()
    try:
        with duckdb.connect(str(work / "retrieval.duckdb")) as con:
            configure(con, args, work)
            open_validation(con, validation, args.pilot)
            result = {"graph": graph(con, args, config["index"], cutoff)}
            print(json.dumps(result["graph"]), flush=True)
            if not (args.pilot or args.graph_only):
                result["cf"] = cf_index(con, config["index"])
                print(json.dumps(result["cf"]), flush=True)
            if not (args.pilot or args.graph_only or args.cf_only):
                from src.candidate_sources import build_sources
                result["sources"] = build_sources(con, cutoff, config, baseline["baseline"])
                print(json.dumps(result["sources"]), flush=True)
            if not (args.pilot or args.graph_only or args.cf_only or args.sources_only):
                result.update(build_fixed_pool(con, work, config, cutoff, selection) if selection is not None
                              else run_experiments(con, work, config, cutoff))
    finally:
        stop.set()
        thread.join()
    result.update(seconds=perf_counter()-started, peak_rss_bytes=peak,
                  available_ram_bytes_at_start=available, cutoff_us=cutoff, work_dir=str(work))
    name = ("pilot.json" if args.pilot else "graph.json" if args.graph_only else
            "cf.json" if args.cf_only else "sources.json" if args.sources_only else "summary.json")
    path = args.work_dir / name
    save_json(path, result)
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
