import hashlib
import json
import tomllib
from contextlib import contextmanager
from pathlib import Path

import duckdb

from src.temporal import HOUR_US, prepare_split


def read_config(path: Path) -> dict:
    with path.open("rb") as file:
        config = tomllib.load(file)
    temporal = config["temporal"]
    offsets = temporal["hours_before_cutoff"]
    if set(offsets) != {"train_96h", "train_72h", "validation", "local_test"}:
        raise ValueError("Expected two train splits, validation and local_test")
    if temporal["anchor_hours"] <= 0 or temporal["target_hours"] <= 0 or temporal["sample_requests"] < 0:
        raise ValueError("Expected positive windows and a nonnegative sample size")
    ordered = [offsets[role] for role in ("train_96h", "train_72h", "validation", "local_test")]
    gaps = [a-b for a, b in zip(ordered, ordered[1:] + [0])]
    if min(gaps) < temporal["target_hours"]:
        raise ValueError("Target windows must be ordered, disjoint and finish by the common cutoff")
    return config


def _parquet_view(con: duckdb.DuckDBPyConnection, name: str, path: Path) -> None:
    quoted = path.resolve().as_posix().replace("'", "''")
    con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{quoted}')")


@contextmanager
def split_db(data: Path, work: Path, config: dict, split: str, memory: str, threads: int):
    temporal = config["temporal"]
    cutoff = temporal["cutoff_us"] - HOUR_US * temporal["hours_before_cutoff"].get(split, 0)
    paths = {name: data / f"{name}.parquet" for name in ("catalog", "history")}
    if split == "submission":
        paths["public_requests"] = data / "requests.parquet"
    inputs = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths.values()]
    source = Path(__file__).parent
    digest = hashlib.sha256(json.dumps([duckdb.__version__, temporal, inputs], sort_keys=True).encode())
    for module in ("temporal.py", "eligibility.py", "validation_run.py"):
        digest.update((source / module).read_bytes())
    path = work / digest.hexdigest()[:16] / split
    path.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(path / "slice.duckdb")) as con:
        con.execute("SET memory_limit=?", [memory])
        con.execute("SET threads=?", [threads])
        con.execute("SET preserve_insertion_order=false")
        con.execute("SET temp_directory=?", [str(path / "spill")])
        con.execute("SET max_temp_directory_size='100GB'")
        cached = bool(con.execute("SELECT count(*) FROM duckdb_tables() WHERE table_name='slice_ready'").fetchone()[0])
        if not cached:
            con.execute("BEGIN")
            for name, parquet in paths.items():
                _parquet_view(con, name, parquet)
            prepare_split(con, cutoff, temporal["anchor_hours"]*HOUR_US,
                          None if split == "submission" else temporal["target_hours"]*HOUR_US,
                          temporal["sample_requests"], temporal["seed"])
            con.execute("CREATE TABLE slice_ready AS SELECT true AS ready")
            con.execute("COMMIT")
        yield con, cutoff, cached
