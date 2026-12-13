import hashlib
import json
from pathlib import Path
from time import perf_counter

from src.ranking_data import TRAIN_SPLITS, open_ranking_slice
from src.ranking_features import SOURCE_FIELDS, build_feature_stats, feature_query, feature_schema
from src.retrieval_experiments import save_json
from src.retrieval_profile import profile


def load_pool_block(con, split: str, bucket: int | None = None, selected: bool = False):
    joins = ["SEMI JOIN requests USING(request_id)"]
    if selected:
        joins.append("SEMI JOIN selected_requests USING(request_id)")
    filters = ""
    if bucket is not None:
        filters = (f"WHERE ends_with(p.filename,'part-{bucket:02}.parquet')" if split=="validation"
                   else f"WHERE hash(p.request_id)%8={bucket}")
    selector = f"FROM candidate_pool p {' '.join(joins)} {filters}"
    if split == "validation":
        con.execute(f"""CREATE OR REPLACE TEMP TABLE feature_pool AS
            SELECT p.request_id,p.candidate_item_id,p.rank,p.fusion_score,p.source_features {selector}
            """)
    else:
        details = ",".join(f"{name}:=s.{name}" for name in SOURCE_FIELDS)
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE feature_pool AS
            WITH chosen AS (SELECT p.* {selector})
            SELECT p.request_id,p.candidate_item_id,p.rank,p.fusion_score,
                map(list(s.source ORDER BY s.source),list(struct_pack({details}) ORDER BY s.source)) AS source_features
            FROM chosen p JOIN sources s ON s.request_id=p.request_id AND s.item_id=p.candidate_item_id
            GROUP BY p.request_id,p.candidate_item_id,p.rank,p.fusion_score
            """)


def select_fit_requests(con, split: str):
    condition = "HAVING count(t.item_id)>0 AND count(t.item_id)<count(*)" if split in TRAIN_SPLITS else "HAVING count(t.item_id)>0"
    if split in TRAIN_SPLITS:
        con.execute(f"""
            CREATE TEMP TABLE selected_requests AS SELECT p.request_id
            FROM candidate_pool p LEFT JOIN targets t ON p.request_id=t.request_id AND p.candidate_item_id=t.item_id
            GROUP BY p.request_id {condition}
            """)
    else:
        con.execute("CREATE TEMP TABLE selected_requests AS SELECT DISTINCT request_id FROM targets")


def prepare_fit(work: Path, split: str, memory: str = "4GB", threads: int = 4, pilot: bool = False):
    started = perf_counter()
    con, directory, cutoff, resources = open_ranking_slice(work, split, memory, threads, pilot)
    with con:
        implementation = Path(__file__).parent
        key = hashlib.sha256((implementation/"ranking_features.py").read_bytes()+Path(__file__).read_bytes()).hexdigest()[:12]
        output = directory / f"fit_{key}.parquet"
        manifest = output.with_suffix(".json")
        if output.is_file() and manifest.is_file():
            return output, json.loads(manifest.read_text(encoding="utf-8"))
        _, resources["aggregates"] = profile(lambda: build_feature_stats(con, cutoff, reuse=True))
        print(f"{split} feature aggregates ready", flush=True)
        select_fit_requests(con, split)
        if pilot:
            con.execute("""
                CREATE OR REPLACE TEMP TABLE selected_requests AS
                SELECT request_id FROM selected_requests SEMI JOIN requests USING(request_id)
                ORDER BY hash(request_id,42),request_id LIMIT 20
                """)
        _, resources["pool_block"] = profile(lambda: load_pool_block(con, split, selected=True))
        n_pool = con.execute("SELECT count(*) FROM feature_pool").fetchone()[0]
        temporary = output.with_suffix(".tmp")
        data_query = f"""
            SELECT '{split}' AS split,f.*, (t.item_id IS NOT NULL)::UTINYINT AS label
            FROM ({feature_query(cutoff)}) f LEFT JOIN targets t
              ON f.request_id=t.request_id AND f.candidate_item_id=t.item_id
            ORDER BY f.request_id,f.fusion_rank
            """
        expected_names = ["split","request_id","candidate_item_id",*feature_schema(),"label"]
        actual_names = [r[0] for r in con.execute(f"DESCRIBE ({data_query})").fetchall()]
        if actual_names != expected_names:
            raise ValueError("Feature schema order differs from the training contract")
        _, resources["feature_block"] = profile(lambda: con.execute(
            f"COPY ({data_query}) TO ? (FORMAT PARQUET,COMPRESSION ZSTD)", [str(temporary)]))
        rows, groups, labels = con.execute("SELECT count(*),count(DISTINCT request_id),sum(label) "
                                          "FROM read_parquet(?)", [str(temporary)]).fetchone()
        if rows != n_pool or not rows:
            raise ValueError(f"{split}: unexpected feature row count {rows} (pool {n_pool})")
        temporary.replace(output)
        result = {"split":split,"cutoff_us":cutoff,"rows":rows,"groups":groups,"positive_candidates":labels,
                  "target_pairs":con.execute("SELECT count(*) FROM targets").fetchone()[0],
                  "total_requests":con.execute("SELECT count(*) FROM validation.main.requests").fetchone()[0],
                  "feature_count":len(feature_schema()),"file_bytes":output.stat().st_size,
                  "wall_seconds":perf_counter()-started,"resources":resources}
        save_json(manifest,result)
        return output,result
