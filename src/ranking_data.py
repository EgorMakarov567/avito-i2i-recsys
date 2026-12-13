import hashlib
import json
import os
import tomllib
from pathlib import Path
from types import SimpleNamespace

import duckdb

from scripts.retrieve import cf_index, configure, graph, validation_inputs
from src.candidate_fusion import candidate_order
from src.candidate_sources import build_sources
from src.retrieval_profile import profile
from src.temporal import HOUR_US


TRAIN_SPLITS = ("train_96h", "train_72h")
BASELINE_DIR = Path("artifacts/baseline")
RETRIEVAL_REPORT = Path("artifacts/retrieval/summary.json")


def load_config(path: Path) -> dict:
    with path.open("rb") as file:
        return tomllib.load(file)


def original_split(split: str):
    temporal = load_config(Path("configs/baseline.toml"))["temporal"]
    names = ("catalog","history","requests") if split=="submission" else ("catalog","history")
    data = [(Path("data/raw")/f"{name}.parquet").resolve() for name in names]
    inputs = [(str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in data]
    digest = hashlib.sha256(json.dumps([duckdb.__version__,temporal,inputs],sort_keys=True).encode())
    implementation = Path(__file__).parent
    for module in ("temporal.py","eligibility.py","validation_run.py"):
        digest.update((implementation/module).read_bytes())
    path = BASELINE_DIR / digest.hexdigest()[:16] / split / "slice.duckdb"
    if not path.is_file():
        raise ValueError(f"Expected temporal cache produced by the current config: {path}")
    cutoff = temporal["cutoff_us"]-HOUR_US*temporal["hours_before_cutoff"].get(split, 0)
    with duckdb.connect(str(path), read_only=True) as db:
        count, sha = db.execute("""
            SELECT count(*),sha256(string_agg(request_id,',' ORDER BY request_id)) FROM requests
            """).fetchone()
    if split == "validation":
        frozen = load_config(Path("configs/retrieval.toml"))["validation"]["request_ids_sha256"]
        if sha != frozen:
            raise ValueError("Validation request set differs from retrieval")
    inputs = validation_inputs(path, cutoff, sha)
    return path, cutoff, count, sha, inputs


def retrieval_protocol() -> tuple[dict, list[Path], dict]:
    path = Path(os.environ.get("AVITO_RANK_RETRIEVAL_MANIFEST",str(RETRIEVAL_REPORT)))
    retrieval = json.loads(path.read_text(encoding="utf-8"))
    if retrieval["config"] != load_config(Path("configs/retrieval.toml")):
        raise ValueError("Retrieval settings differ from the frozen validation pool")
    sources = retrieval["experiments"]["combined_"+retrieval["winner"]]["sources"]
    pool = Path(retrieval["candidate_pool"]["directory"])
    files = [pool/f"part-{index:02}.parquet" for index in range(8)]
    if set(files)!=set(pool.glob("*.parquet")) or retrieval["candidate_pool"]["shards"]!=8:
        raise ValueError(f"Missing or unexpected validation pool shards at {pool}")
    expected_ids = retrieval["config"]["validation"]["request_ids_sha256"]
    if retrieval["validation"]["request_ids_sha256"]!=expected_ids:
        raise ValueError("Retrieval manifest request IDs do not match validation")
    stamp = [(f.name,f.stat().st_size,f.stat().st_mtime_ns) for f in files]
    protocol = {"method":retrieval["winner"],"sources":sources,"request_ids_sha256":expected_ids,
                "cutoff_us":retrieval["cutoff_us"],"pool_rows":retrieval["candidate_pool"]["rows"],
                "pool_file_identity":stamp}
    return retrieval,files,protocol


def ranking_directory(work, split, pilot=False, temporal_source=None):
    path, cutoff, count, sha, inputs = temporal_source or original_split(split)
    baseline = load_config(Path("configs/baseline.toml"))
    retrieval,files,protocol = retrieval_protocol()
    fingerprint = [duckdb.__version__, cutoff, str(path.resolve()),count,sha,pilot,baseline,retrieval["config"],
                   protocol["method"],protocol["sources"]]
    if split=="validation":
        fingerprint.append(protocol)
    for data in [path,*inputs]:
        stat = data.stat()
        fingerprint.append((str(data.resolve()),stat.st_size,stat.st_mtime_ns))
    digest = hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode())
    implementation = Path(__file__).parent
    for name in ("collaborative.py","item_cf.py","candidate_sources.py","candidate_fusion.py","retrieval.py"):
        digest.update((implementation/name).read_bytes())
    directory = work / split / digest.hexdigest()[:16]
    return directory,path,cutoff,count,baseline,retrieval,files,protocol


def open_ranking_slice(work: Path, split: str, memory: str = "4GB", threads: int = 4, pilot: bool = False,
                       temporal_source=None):
    if temporal_source is not None and not split.startswith("train_"):
        raise ValueError("An alternate temporal source is allowed only for a new training cutoff")
    directory,path,cutoff,count,baseline,retrieval,files,protocol = ranking_directory(work,split,pilot,temporal_source)
    directory.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(directory / "rank.duckdb"))
    try:
        options = SimpleNamespace(memory_limit=memory, threads=threads, pilot=pilot, expected_requests=count)
        configure(con, options, directory)
        quoted = path.resolve().as_posix().replace("'", "''")
        con.execute(f"ATTACH '{quoted}' AS validation (READ_ONLY)")
        for name in ("catalog", "past", "blocked", "user_events", "requests"):
            con.execute(f"CREATE OR REPLACE TEMP VIEW {name} AS SELECT * FROM validation.main.{name}")
        if split == "submission":
            con.execute("CREATE TEMP VIEW public_requests AS SELECT * FROM validation.main.public_requests")
            con.execute("CREATE TEMP VIEW targets AS SELECT NULL::VARCHAR request_id,NULL::INT item_id WHERE false")
        else:
            con.execute("CREATE TEMP VIEW targets AS SELECT * FROM validation.main.targets")
        if pilot:
            con.execute("""
                CREATE OR REPLACE TEMP VIEW requests AS SELECT * FROM validation.main.requests
                ORDER BY hash(request_id,42),request_id LIMIT 1200
                """)
        resources = {}
        if split == "validation":
            paths = [str(file) for file in files]
            row_count = con.execute("SELECT sum(num_rows) FROM parquet_file_metadata(?)",[paths]).fetchone()[0]
            stats = con.execute("""
                SELECT path_in_schema,stats_min_value,stats_max_value FROM parquet_metadata(?)
                WHERE path_in_schema IN ('split','cutoff_us') GROUP BY ALL
                """,[paths]).fetchall()
            if row_count!=protocol["pool_rows"] or set(stats)!={
                ("split","validation","validation"),("cutoff_us",str(cutoff),str(cutoff))}:
                raise ValueError("Validation pool cutoff, role or row count differs from the retrieval manifest")
            quoted_glob = (files[0].parent.resolve().as_posix() + "/*.parquet").replace("'", "''")
            con.execute(f"CREATE TEMP VIEW candidate_pool AS SELECT * FROM read_parquet('{quoted_glob}',filename=true)")
        else:
            _, resources["graph"] = profile(lambda: graph(con, options, retrieval["config"]["index"], cutoff))
            _, resources["cf"] = profile(lambda: cf_index(con, retrieval["config"]["index"]))
            if (split in TRAIN_SPLITS or temporal_source is not None) and not pilot:
                # Index construction above uses every independently formed historical request.
                con.execute("""
                    CREATE OR REPLACE TEMP VIEW requests AS SELECT *
                    FROM validation.main.requests SEMI JOIN targets USING(request_id)
                    """)
            _, resources["sources"] = profile(lambda: build_sources(con, cutoff, retrieval["config"], baseline["baseline"]))
            exists = con.execute("SELECT count(*) FROM duckdb_tables() WHERE table_name='rank_pool'").fetchone()[0]
            if not exists:
                order = candidate_order("sources",protocol["sources"],protocol["method"],retrieval["config"]["fusion"])
                def materialize():
                    con.execute(f"CREATE TABLE rank_pool AS {order}")
                _, resources["pool"] = profile(materialize)
            con.execute("CREATE TEMP VIEW candidate_pool AS SELECT request_id,item_id AS candidate_item_id,rank,"
                        "score AS fusion_score FROM rank_pool")
        return con, directory, cutoff, resources
    except BaseException:
        con.close()
        raise
