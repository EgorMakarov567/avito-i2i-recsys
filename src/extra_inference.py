import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import duckdb
import lightgbm as lgb

from src.als_retrieval import als_directory
from src.als_signals import ALS_FEATURES, Embeddings, score_pairs
from src.candidate_fusion import candidate_order
from src.candidate_sources import collaborative_sources, cold_candidates, create_sources
from src.collaborative import build_links, build_seeds
from src.item_cf import build_cf
from src.ranking_data import load_config, original_split, ranking_directory
from src.ranked_inference import score_block
from src.ranking_blocks import load_pool_block
from src.ranking_features import WINDOWS, feature_query, feature_schema
from src.retrieval import _save_ranked, build_popularity, user_history
from src.retrieval_experiments import save_json
from src.temporal import HOUR_US


ROOT = Path("artifacts/extra")
RANKING = Path("artifacts/ranking")
OPTIMIZATION = Path("artifacts/optimization")
BUCKETS = 64


def attach(con, path, alias):
    escaped = Path(path).resolve().as_posix().replace("'", "''")
    con.execute(f"ATTACH '{escaped}' AS {alias} (READ_ONLY)")


def paths(work=ROOT):
    source, cutoff, _, _, _ = original_split("submission")
    rank_db = ranking_directory(RANKING, "submission")[0] / "rank.duckdb"
    extra = Path("data/raw/requests_extra.parquet").resolve()
    identity = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in (source, rank_db, extra)]
    key = hashlib.sha256(json.dumps([identity, BUCKETS]).encode()).hexdigest()[:16]
    root = work / key
    root.mkdir(parents=True, exist_ok=True)
    return root, source, rank_db, extra, cutoff


def prepare(work=ROOT):
    root, source, rank_db, extra, cutoff = paths(work)
    config = load_config(Path("configs/retrieval.toml"))
    baseline = load_config(Path("configs/baseline.toml"))["baseline"]
    print(f"Extra cache: {root}", flush=True)
    with duckdb.connect(str(root / "extra.duckdb")) as con:
        con.execute("SET threads=8; SET memory_limit='8GB'; SET preserve_insertion_order=false; "
                    "SET enable_progress_bar=false; SET max_temp_directory_size='64GB'")
        con.execute("SET temp_directory=?", [str(root / "prep_spill")])
        attach(con, source, "public_time")
        attach(con, rank_db, "public_rank")
        version = hashlib.sha256(Path(feature_query.__code__.co_filename).read_bytes() + str(cutoff).encode()).hexdigest()
        if not con.execute("SELECT 1 FROM public_rank.main.feature_stats_version WHERE version=?", [version]).fetchall():
            raise ValueError("The public feature cache does not match the final feature SQL")
        con.execute("CREATE TABLE IF NOT EXISTS stages (name VARCHAR PRIMARY KEY)")

        def stage(name, operation):
            if con.execute("SELECT 1 FROM stages WHERE name=?", [name]).fetchall():
                return
            start = perf_counter()
            con.execute("BEGIN")
            operation()
            con.execute("INSERT INTO stages VALUES (?)", [name])
            con.execute("COMMIT")
            print(f"Extra {name} ready in {perf_counter() - start:.1f}s", flush=True)

        for relation in ("catalog", "past"):
            con.execute(f"CREATE TEMP VIEW {relation} AS SELECT * FROM public_time.main.{relation}")
        for relation in ("graph_events", "graph_activity"):
            con.execute(f"CREATE TEMP VIEW {relation} AS SELECT * FROM public_rank.main.{relation}")

        def history():
            quoted = extra.as_posix().replace("'", "''")
            con.execute(f"""
                CREATE TABLE extra_input AS SELECT * FROM read_parquet('{quoted}');
                CREATE TABLE requests AS
                SELECT r.*, c.microcat_id, c.region_id, c.location_id, (hash(r.user_id)%{BUCKETS})::UTINYINT AS batch
                FROM extra_input r ANTI JOIN public_time.main.public_requests p USING(request_id)
                LEFT JOIN catalog c ON c.item_id=r.anchor_item_id ORDER BY batch, request_id;

                CREATE TABLE user_batches AS SELECT DISTINCT user_id, batch FROM requests;
                CREATE TABLE user_events AS
                SELECT h.user_id,h.item_id,h.event_type,h.event_time_offset_us,u.batch
                FROM past h JOIN user_batches u USING(user_id) ORDER BY u.batch;
                CREATE TABLE blocked AS
                SELECT DISTINCT user_id, item_id, batch FROM user_events
                WHERE event_type='first_text_message' ORDER BY batch;
                """)
            bad = con.execute("""
                SELECT count(*) FROM public_time.main.public_requests p
                LEFT JOIN extra_input e USING(request_id)
                WHERE e.request_id IS NULL OR e.user_id IS DISTINCT FROM p.user_id
                    OR e.anchor_item_id IS DISTINCT FROM p.anchor_item_id
                    OR e.anchor_view_offset_us IS DISTINCT FROM p.anchor_view_offset_us
                """).fetchone()[0]
            count, unique = con.execute("SELECT count(*), count(DISTINCT request_id) FROM extra_input").fetchone()
            if bad or count != unique:
                raise ValueError("Extra requests must be unique and include unchanged public requests")
            build_seeds(con, cutoff, config["index"])
            con.execute("""
                CREATE TABLE seeds_by_batch AS SELECT s.*,r.batch FROM seeds s JOIN requests r USING(request_id) ORDER BY r.batch;
                CREATE TABLE new_seeds AS SELECT item_id FROM seed_items ANTI JOIN public_rank.main.seed_items USING(item_id);
                """)

        stage("history", history)

        def collaborative():
            weights = config["index"]["event_weights"]
            con.execute("CREATE OR REPLACE TABLE seed_items AS SELECT * FROM new_seeds")
            con.execute(f"""
                CREATE TABLE weighted_events AS
                SELECT *, CASE event_type WHEN 'view' THEN {weights[0]} WHEN 'favorite' THEN {weights[1]}
                          ELSE {weights[2]} END AS weight FROM graph_events ORDER BY bucket
                """)
            build_links(con, config["index"])

        stage("links", collaborative)

        def item_cf():
            con.execute("""
                CREATE OR REPLACE TABLE seed_items AS
                SELECT DISTINCT anchor_item_id AS item_id FROM requests SEMI JOIN new_seeds ON anchor_item_id=item_id
                """)
            build_cf(con, config["index"])
            con.execute("CREATE TABLE new_cf_links AS SELECT * FROM cf_links")

        stage("cf", item_cf)

        def popularity():
            build_popularity(con, cutoff, baseline)
            limit = config["fusion"]["candidate_limit"]
            con.execute(f"""
                CREATE TABLE extra_popularity AS SELECT * FROM item_popularity;
                CREATE TABLE group_top AS
                SELECT c.item_id,c.microcat_id,c.region_id,coalesce(p.recent,0) AS score
                FROM catalog c JOIN group_padding g USING(microcat_id,region_id)
                LEFT JOIN item_popularity p USING(item_id)
                QUALIFY row_number() OVER (PARTITION BY c.microcat_id,c.region_id
                    ORDER BY coalesce(p.recent,0) DESC,c.item_id)<={limit}+g.padding;
                CREATE TABLE request_context AS
                WITH sizes AS (
                    SELECT microcat_id,region_id,count(*) AS n FROM catalog GROUP BY ALL
                )
                SELECT r.request_id,s.n-coalesce(g.n,0)-(a.item_id IS NULL)::INT AS eligible_items,r.batch
                FROM requests r LEFT JOIN sizes s USING(microcat_id,region_id)
                LEFT JOIN group_blocks g USING(user_id,microcat_id,region_id)
                LEFT JOIN blocked a ON a.user_id=r.user_id AND a.item_id=r.anchor_item_id ORDER BY r.batch;
                """)

        stage("popularity", popularity)

        def features():
            windows = ",".join(f"count(*) FILTER(WHERE event_type='view' AND event_time_offset_us>={cutoff-h*HOUR_US}) AS v{h}"
                               for h in WINDOWS)
            con.execute(f"""
                CREATE TABLE ui_stats AS
                SELECT user_id,item_id,batch,count(*) AS events,
                    count(*) FILTER(WHERE event_type='view') AS views,
                    count(*) FILTER(WHERE event_type='favorite') AS favorites,
                    min(event_time_offset_us) FILTER(WHERE event_type='view') AS first_view,
                    max(event_time_offset_us) FILTER(WHERE event_type='view') AS last_view,
                    max(event_time_offset_us) FILTER(WHERE event_type='favorite') AS last_favorite,{windows}
                FROM user_events GROUP BY user_id,item_id,batch ORDER BY batch;
                CREATE TABLE buyer_locations AS
                SELECT u.user_id,c.microcat_id,c.region_id,c.location_id,sum(u.events)::BIGINT AS events,u.batch
                FROM ui_stats u JOIN catalog c USING(item_id)
                WHERE c.region_id IS NOT NULL GROUP BY ALL ORDER BY u.batch;
                CREATE TABLE buyer_groups AS
                SELECT user_id,microcat_id,region_id,sum(events)::BIGINT AS events,count(*) AS locations,batch
                FROM buyer_locations GROUP BY ALL ORDER BY batch;
                """)

        stage("features", features)
    return root


def open_scoring(work, worker, threads):
    root, source, rank_db, _, cutoff = paths(work)
    con = duckdb.connect()
    try:
        con.execute("SET threads=?", [threads])
        con.execute("SET memory_limit='4GB'; SET preserve_insertion_order=false; SET enable_progress_bar=false; "
                    "SET max_temp_directory_size='32GB'")
        con.execute("SET temp_directory=?", [str(root / f"score_spill_{worker}")])
        attach(con, root / "extra.duckdb", "extra")
        attach(con, source, "public_time")
        attach(con, rank_db, "public_rank")
        con.execute("""
            CREATE TEMP VIEW catalog AS SELECT * FROM public_time.main.catalog;
            CREATE TEMP VIEW item_stats AS SELECT * FROM public_rank.main.item_stats;
            CREATE TEMP VIEW buyer_stats AS SELECT * FROM public_rank.main.buyer_stats;
            CREATE TEMP VIEW item_popularity AS SELECT * FROM extra.main.extra_popularity;
            CREATE TEMP VIEW group_top AS SELECT * FROM extra.main.group_top;
            """)
        con.fetchall()
        return root, con, cutoff
    except BaseException:
        con.close()
        raise


def select_batch(con, bucket):
    for relation in ("requests", "user_events", "blocked", "ui_stats", "buyer_locations", "buyer_groups", "request_context"):
        con.execute(f"CREATE OR REPLACE TEMP VIEW {relation} AS SELECT * FROM extra.main.{relation} WHERE batch={bucket}")
    con.execute(f"CREATE OR REPLACE TEMP TABLE seeds AS SELECT * FROM extra.main.seeds_by_batch WHERE batch={bucket}")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE seed_batch AS SELECT DISTINCT item_id FROM seeds;
        CREATE OR REPLACE TEMP TABLE anchor_batch AS SELECT DISTINCT item_id FROM seeds WHERE is_anchor;
        CREATE OR REPLACE TEMP TABLE links AS
        SELECT l.* FROM public_rank.main.links l SEMI JOIN seed_batch s ON seed_item_id=s.item_id
        UNION ALL SELECT l.* FROM extra.main.links l SEMI JOIN seed_batch s ON seed_item_id=s.item_id;
        CREATE OR REPLACE TEMP TABLE cf_links AS
        SELECT l.* FROM public_rank.main.cf_links l SEMI JOIN anchor_batch s ON seed_item_id=s.item_id
        UNION ALL SELECT l.* FROM extra.main.new_cf_links l SEMI JOIN anchor_batch s ON seed_item_id=s.item_id;
        """)


def batch_candidates(con, cutoff, retrieval, selection, baseline):
    limit = retrieval["fusion"]["candidate_limit"]
    create_sources(con)
    _save_ranked(con, "popularity", """
        SELECT r.request_id,p.item_id,p.score FROM requests r JOIN group_top p USING(microcat_id,region_id)
        """, limit)
    user_history(con, cutoff, baseline, limit)
    con.execute("""
        INSERT INTO sources BY NAME SELECT request_id,item_id,'popularity' AS source,rank,score FROM popularity;
        INSERT INTO sources BY NAME SELECT request_id,item_id,'history' AS source,rank,score FROM personal;
        """)
    collaborative_sources(con, limit)
    cold_candidates(con, retrieval["fusion"]["cold_quota"])
    query = candidate_order("sources", selection["sources"], selection["method"], retrieval["fusion"])
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE candidate_pool AS
        SELECT request_id,item_id AS candidate_item_id,rank,score AS fusion_score FROM ({query})
        """)
    load_pool_block(con, "submission")


def scoring_inputs(work):
    root, _, _, _, cutoff = paths(work)
    config = load_config(Path("configs/final.toml"))
    factors, _ = als_directory(OPTIMIZATION, cutoff, config["als"], 1)
    files = [Path(name) for name in ("configs/final.toml", "configs/retrieval.toml", "configs/baseline.toml",
             "src/ranked_inference.py", "src/ranking_features.py", "src/als_signals.py")]
    files.extend([Path(__file__), root / "extra.duckdb", factors / "fit.json"])
    files.extend(factors / f"{name}.npy" for name in ("users", "items", "user_factors", "item_factors"))
    digest = hashlib.sha256()
    for path in files:
        with path.open("rb") as file:
            digest.update(hashlib.file_digest(file, "sha256").digest())
    return digest.hexdigest()


def score_batches(work, buckets, worker=0, threads=4, inputs_sha256=None):
    inputs_sha256 = inputs_sha256 or scoring_inputs(work)
    root, con, cutoff = open_scoring(work, worker, threads)
    config = load_config(Path("configs/final.toml"))
    retrieval = load_config(Path("configs/retrieval.toml"))
    baseline = load_config(Path("configs/baseline.toml"))["baseline"]
    manifest = json.loads((OPTIMIZATION / "als_submission" / "summary.json").read_text(encoding="utf-8"))
    model = Path(manifest["model"])
    with model.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != config["reference"]["model_sha256"] or digest != manifest["model_sha256"]:
        raise ValueError("Extra inference requires the verified public ranker")
    booster = lgb.Booster(model_file=str(model))
    if booster.feature_name() != [*feature_schema(), *ALS_FEATURES] or booster.current_iteration() != config["checkpoint"]["iteration"]:
        raise ValueError("Extra inference requires the frozen checkpoint and feature order")
    factor_dir, _ = als_directory(OPTIMIZATION, cutoff, config["als"], 1)
    fit = json.loads((factor_dir / "fit.json").read_text(encoding="utf-8"))
    if fit != manifest["als_fit"]:
        raise ValueError("Extra inference requires the verified cutoff-0 ALS factors")
    embeddings = Embeddings(factor_dir)
    rank_settings = {"parameters": {"n_jobs": threads}, "depth": config["checkpoint"]["depth"],
                     "use_model": True, "blend_model_weight": 1.0}
    with con:
        for bucket in buckets:
            destination = root / f"batch_{bucket:02}.json"
            if destination.is_file():
                existing = json.loads(destination.read_text(encoding="utf-8"))
                if existing.get("inputs_sha256") == inputs_sha256 and existing["model_sha256"] == digest:
                    continue
                raise ValueError(f"Batch {bucket} belongs to different scoring inputs")
            start = perf_counter()
            select_batch(con, bucket)
            requests = {row[0]: row[1:] for row in con.execute("""
                SELECT request_id,user_id,anchor_item_id,microcat_id,region_id FROM requests
                """).fetchall()}
            seeds = defaultdict(list)
            for request, item, weight in con.execute("SELECT request_id,item_id,seed_weight FROM seeds ORDER BY request_id,item_id").fetchall():
                seeds[request].append((item, weight))
            context = (requests, seeds, {})
            batch_candidates(con, cutoff, retrieval, config["retrieval"], baseline)
            created = perf_counter()
            result, _, rows, _, _ = score_block(con, cutoff, booster, rank_settings, repeat=False,
                supplemental=(ALS_FEATURES, lambda req, items: score_pairs(embeddings, context, req, items)))
            if rows != con.execute("SELECT count(*) FROM candidate_pool").fetchone()[0]:
                raise ValueError("The feature join changed the extra candidate pool")
            save_json(destination, {"rankings": {r: result.get(r, []) for r in sorted(requests)}, "rows": rows,
                                    "model_sha256": digest, "inputs_sha256": inputs_sha256,
                                    "seconds": perf_counter() - start})
            duration = perf_counter() - start
            print(f"Extra batch {bucket:02}/{BUCKETS-1}: {len(requests):,} requests, {rows:,} candidates, "
                  f"generate {created-start:.1f}s, score {perf_counter()-created:.1f}s, total {duration:.1f}s", flush=True)
