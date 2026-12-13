import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import duckdb

from scripts.reproduce_ranker import sha256
from src.experiments import check_submission
from src.extra_inference import BUCKETS, OPTIMIZATION, ROOT, paths, prepare, score_batches, scoring_inputs
from src.ranking_data import load_config
from src.retrieval_experiments import save_json


MAX_GIT_BLOB = 100 * 2**20


def public_rows(path, expected):
    if sha256(path) != expected:
        raise ValueError("The primary answer.csv SHA-256 differs from the release")
    with path.open(encoding="utf-8", newline="") as file:
        return {row["request_id"]: row["item_ids"] for row in csv.DictReader(file, strict=True)}


def verify(output, primary, data, config):
    known = public_rows(primary, config["reference"]["answer_sha256"])
    if output.stat().st_size > MAX_GIT_BLOB:
        raise ValueError("answer_extra.csv exceeds 100 MiB")
    with output.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file, strict=True)
        if next(reader, None) != ["request_id", "item_ids"]:
            raise ValueError("Invalid UTF-8 CSV header")
        for request, items in reader:
            if request in known and items != known[request]:
                raise ValueError("A primary prediction differs in answer_extra.csv")
    with duckdb.connect() as con:
        con.execute("SET threads=4; SET memory_limit='6GB'")
        con.execute("SET enable_progress_bar=false")
        for table, file in (("catalog", "catalog"), ("history", "history"),
                            ("public_requests", "requests_extra"), ("main_requests", "requests")):
            parquet = (data / f"{file}.parquet").resolve().as_posix().replace("'", "''")
            con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{parquet}')")
        con.execute("""
            CREATE VIEW requests AS SELECT r.*, c.microcat_id,c.region_id
            FROM public_requests r LEFT JOIN catalog c ON c.item_id=r.anchor_item_id;
            CREATE VIEW blocked AS
            SELECT h.user_id,h.item_id FROM history h SEMI JOIN public_requests r USING (user_id)
            WHERE h.event_type='first_text_message' AND h.event_time_offset_us<0;
            """)
        if con.execute("""
            SELECT count(*) FROM (
                SELECT request_id,user_id,anchor_item_id,anchor_view_offset_us FROM main_requests
                EXCEPT SELECT request_id,user_id,anchor_item_id,anchor_view_offset_us FROM public_requests
            )
            """).fetchone()[0]:
            raise ValueError("The extra input differs from the primary request metadata")
        if known.keys() != {r[0] for r in con.execute("SELECT request_id FROM main_requests").fetchall()}:
            raise ValueError("The primary answer does not cover the original requests")
        checked = check_submission(con, output, max_bytes=MAX_GIT_BLOB)
    if checked["requests"] != config["reference"]["extra_requests"]:
        raise ValueError("Extra request count differs from the frozen input count")
    return {**checked, "primary_requests": len(known), "additional_requests": checked["requests"] - len(known),
            "primary_sha256": config["reference"]["answer_sha256"]}


def export(work, output, primary, workers, threads):
    started = perf_counter()
    config = load_config(Path("configs/final.toml"))
    data = Path("data/raw")
    if output.resolve() == primary.resolve():
        raise ValueError("The extra answer output must differ from the primary CSV")
    if output.is_file():
        checked = verify(output, primary, data, config)
        root, *_ = paths(work)
        manifest_path = root / "summary.json"
        if not manifest_path.is_file():
            raise ValueError("Existing CSV has no scoring manifest. Use --verify-only to check its content")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (checked["sha256"] != manifest["sha256"] or manifest["inputs_sha256"] != scoring_inputs(work)
                or manifest["model_sha256"] != config["reference"]["model_sha256"]):
            raise ValueError("Existing CSV differs from its scoring manifest")
        return manifest
    rows = public_rows(primary, config["reference"]["answer_sha256"])
    root = prepare(work)
    inputs = scoring_inputs(work)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(score_batches, work, range(worker, BUCKETS, workers), worker, threads, inputs)
                   for worker in range(workers)]
        for future in futures:
            future.result()
    for batch in range(BUCKETS):
        shard = json.loads((root / f"batch_{batch:02}.json").read_text(encoding="utf-8"))
        if (shard["model_sha256"] != config["reference"]["model_sha256"] or shard["inputs_sha256"] != inputs
                or rows.keys() & shard["rankings"].keys()):
            raise ValueError("A saved batch has different inputs, a different model, or duplicate requests")
        rows.update((request, " ".join(map(str, items))) for request, items in shard["rankings"].items())
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output.parent, delete=False) as file:
        pending = Path(file.name)
    try:
        with pending.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(("request_id", "item_ids"))
            writer.writerows(sorted(rows.items()))
        checked = verify(pending, primary, data, config)
        if output.is_file():
            raise FileExistsError(output)
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    result = {**checked, "path": output.as_posix(), "model_sha256": config["reference"]["model_sha256"],
              "inputs_sha256": inputs,
              "wall_seconds": perf_counter() - started}
    save_json(root / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Export and verify the full requests_extra answer")
    parser.add_argument("--work-dir", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=Path("answer_extra.csv"))
    parser.add_argument("--primary", type=Path, default=OPTIMIZATION / "als_submission" / "answer.csv")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if min(args.workers, args.threads) < 1:
        parser.error("Workers and threads must be positive")
    try:
        if args.verify_only:
            result = verify(args.output, args.primary, Path("data/raw"), load_config(Path("configs/final.toml")))
        else:
            result = export(args.work_dir, args.output, args.primary, args.workers, args.threads)
    except (ValueError, OSError, duckdb.Error) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
