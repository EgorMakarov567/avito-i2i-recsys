import argparse
import json
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import psutil

from scripts.validate import add_data_arguments
from src.experiments import (
    TABLES, check_submission, diagnostics, evaluate_selected, rank_selected, validate_variants, write_submission,
)
from src.temporal import HOUR_US, split_counts
from src.validation_run import read_config, split_db


def audit_public_requests(con, cutoff: int, anchor_window: int) -> dict:
    cursor = con.execute("""
        WITH views AS (
            SELECT user_id,item_id,max(event_time_offset_us) AS latest,count(*) AS views
            FROM past WHERE event_type='view' AND event_time_offset_us>=? GROUP BY ALL
        ), latest_user AS (
            SELECT v.user_id,max(latest) AS latest FROM views v
            SEMI JOIN request_users u USING(user_id) GROUP BY v.user_id
        )
        SELECT (SELECT count(*) FROM views) AS six_hour_pairs,count(*) AS requests,
            count(DISTINCT (r.user_id,r.anchor_item_id)) AS unique_pairs,
            count(*) FILTER (WHERE r.anchor_view_offset_us=v.latest) AS latest_pair_view,
            count(*) FILTER (WHERE r.anchor_view_offset_us=u.latest) AS latest_user_view,
            count(*) FILTER (WHERE v.views>1) AS multiple_pair_views,
            count(*) FILTER (WHERE r.request_id=concat('r_',r.user_id,'_',r.anchor_item_id)) AS matching_id_pattern,
            count(*) FILTER (WHERE r.region_id IS NULL) AS unresolved
        FROM requests r LEFT JOIN views v ON v.user_id=r.user_id AND v.item_id=r.anchor_item_id
        LEFT JOIN latest_user u ON r.user_id=u.user_id
        """, [cutoff-anchor_window])
    return dict(zip([col[0] for col in cursor.description], cursor.fetchone()))


def save_json(path: Path, result: dict) -> None:
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> dict:
    config = read_config(args.config)
    settings = config["baseline"]
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    stats = {"splits": {}, "settings": config, "memory_limit": args.memory_limit, "threads": args.threads}

    def database(role: str):
        return split_db(args.data_dir, args.work_dir, config, role, args.memory_limit, args.threads)

    for role in ("train_96h", "train_72h", "validation", "local_test"):
        started = perf_counter()
        with database(role) as (con, cutoff, cached):
            stats["splits"][role] = {"cutoff_us": cutoff, "cached": cached, **split_counts(con),
                                     "prepare_seconds": perf_counter()-started}
            print(f"{role} ready", flush=True)
            if role == "validation":
                stats["validation"] = validate_variants(con, cutoff, settings, args.work_dir)
                stats["diagnostics"] = diagnostics(con)
                selection = {name: stats["validation"][name] for name in ("best_popularity", "winner")}
                save_json(args.work_dir / "selection.json", selection)
                print(f"Selected on validation: {selection}", flush=True)
                if args.validation_only:
                    return stats
            elif role == "local_test":
                started = perf_counter()
                source = rank_selected(con, cutoff, settings, selection)
                stats["local_test"] = {"ranking_seconds": perf_counter()-started, **evaluate_selected(con, source)}

    started = perf_counter()
    with database("submission") as (con, cutoff, cached):
        stats["public_requests"] = audit_public_requests(con, cutoff, config["temporal"]["anchor_hours"]*HOUR_US)
        source = rank_selected(con, cutoff, settings, selection)
        temporary = args.answer.with_suffix(".first.tmp")
        repeated = args.answer.with_suffix(".repeat.tmp")
        stats["submission"] = write_submission(con, source, temporary)
        # Compare byte streams from two independent ranking passes on the same eligible history.
        rank_selected(con, cutoff, settings, selection)
        repeat_stats = write_submission(con, source, repeated)
        if repeat_stats["sha256"] != stats["submission"]["sha256"]:
            raise RuntimeError("Submission reproduction check failed")
        temporary.replace(args.answer)
        repeated.unlink()
        stats["submission"].update(check_submission(con, args.answer), deterministic=True,
                                   cached=cached, seconds=perf_counter()-started)
        con.execute(f"COPY {TABLES[source]} TO ? (FORMAT PARQUET)",
                    [str(args.work_dir / "submission_candidates.parquet")])
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Temporal baseline evaluation and verified answer.csv export")
    add_data_arguments(parser)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--answer", type=Path, default=Path("artifacts/baseline/answer.csv"))
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    if args.report is None:
        args.report = args.work_dir / "validation_summary.json" if args.validation_only else Path("reports/baseline_summary.json")
    started = perf_counter()
    process = psutil.Process()
    stop = Event()
    peak = process.memory_info().rss

    def monitor() -> None:
        nonlocal peak
        while not stop.wait(0.1):
            peak = max(peak, process.memory_info().rss)

    thread = Thread(target=monitor)
    thread.start()
    try:
        stats = run(args)
    finally:
        stop.set()
        thread.join()
    stats.update(wall_seconds=perf_counter()-started, peak_rss_bytes=peak)
    save_json(args.report, stats)
    print(f"Saved {args.report}", flush=True)
    if not args.validation_only:
        print(f"Saved {args.answer}", flush=True)


if __name__ == "__main__":
    main()
