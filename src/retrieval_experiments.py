import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

from src.candidate_fusion import SOURCE_NAMES, candidate_order
from src.eligibility import eligible_items
from src.retrieval_metrics import K_VALUES, SEGMENTS, score_matches, target_labels
from src.retrieval_profile import profile


BASE = ["history", "popularity"]


def save_json(path: Path, payload: dict) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_text(json.dumps(payload, indent=2)+"\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def measure(con, sources, method, settings, total):
    sql = candidate_order("sources", sources, method, settings)
    started = perf_counter()
    con.execute(f"CREATE OR REPLACE TEMP TABLE experiment_ranks AS SELECT request_id,item_id,rank FROM ({sql})")
    generation_seconds = perf_counter()-started
    coverage = con.execute("SELECT count(*) FROM experiment_ranks WHERE rank=1").fetchone()[0]
    fields = ",".join(f"{segment}:=t.{segment}" for segment in SEGMENTS)
    rows = con.execute(f"""
        SELECT list(struct_pack(rank:=p.rank,{fields}) ORDER BY t.item_id) AS target_matches
        FROM target_labels t LEFT JOIN experiment_ranks p USING(request_id,item_id)
        GROUP BY t.request_id ORDER BY t.request_id
        """).fetchall()
    return {"generation_seconds": generation_seconds, **score_matches(rows, total, coverage)}


def export_pool(con, work: Path, sources: list[str], method: str, settings: dict, cutoff: int,
                expected_covered: int | None = None) -> dict:
    with TemporaryDirectory(prefix=f".pending_{method}_", dir=work) as pending:
        output = Path(pending)
        result = _write_shards(con, output, sources, method, settings, cutoff)
        if expected_covered is not None and result["requests_with_candidates"] != expected_covered:
            raise ValueError("Candidate pool coverage differs from the measured ranking")
        published = output.with_name(output.name.replace(".pending_", "candidate_pool_", 1))
        output.rename(published)
        return {**result, "directory": str(work / published.name)}


def _write_shards(con, output: Path, sources: list[str], method: str, settings: dict, cutoff: int) -> dict:
    files = []
    bit_mask = "CASE s.source " + " ".join(
        f"WHEN '{name}' THEN {1<<i}" for i, name in enumerate(SOURCE_NAMES)
    ) + " END"
    for bucket in range(8):
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE bucket_sources AS
            SELECT * FROM sources WHERE hash(request_id)%8={bucket}
            """)
        query = candidate_order("bucket_sources", sources, method, settings)
        shard = output / f"part-{bucket:02}.parquet"
        temporary = shard.with_suffix(".tmp")
        con.execute(f"""
            COPY (
                WITH ranking AS ({query})
                SELECT r.request_id,r.item_id AS candidate_item_id,r.rank,r.score AS fusion_score,
                    {int(cutoff)}::BIGINT AS cutoff_us,'validation' AS split,
                    count(*) AS source_count,bit_or({bit_mask}) AS source_mask,
                    map(list(s.source ORDER BY s.source),list(struct_pack(
                        score:=s.score,rank:=s.rank,raw_score:=s.raw_score,support:=s.support,
                        neighbor_rank:=s.neighbor_rank,anchor_score:=s.anchor_score,
                        max_seed_score:=s.max_seed_score,sum_seed_score:=s.sum_seed_score,seed_count:=s.seed_count
                    ) ORDER BY s.source)) AS source_features
                FROM ranking r JOIN bucket_sources s USING(request_id,item_id)
                GROUP BY r.request_id,r.item_id,r.rank,r.score
                ORDER BY r.request_id,r.rank
            ) TO ? (FORMAT PARQUET,COMPRESSION ZSTD)
            """, [str(temporary)])
        temporary.replace(shard)
        files.append(shard)
        print(f"Candidate pool shard {bucket+1}/8", flush=True)
    con.execute("CREATE OR REPLACE TEMP TABLE pool_keys AS SELECT request_id,candidate_item_id AS item_id,rank "
                "FROM read_parquet(?)", [[str(p) for p in files]])
    counts = con.execute("""
        WITH lengths AS (
            SELECT request_id,count(*) AS n,count(DISTINCT item_id) AS unique_items,
                min(rank) AS first_rank,max(rank) AS last_rank,count(DISTINCT rank) AS unique_ranks
            FROM pool_keys GROUP BY request_id
        )
        SELECT count(*),sum(n),min(n),max(n),avg(n),
            sum(n) FILTER (WHERE n<>unique_items OR n<>last_rank OR first_rank<>1 OR n<>unique_ranks)
        FROM lengths
        """).fetchall()[0]
    allowed = eligible_items(con, "SELECT * FROM pool_keys").count("*").fetchall()[0][0]
    if counts[-1] or counts[3]>settings["candidate_limit"] or allowed!=counts[1]:
        raise ValueError("Candidate pool violates eligibility, uniqueness or rank constraints")
    return {"shards": len(files), "size_bytes": sum(file.stat().st_size for file in files),
            "requests_with_candidates": counts[0], "rows": counts[1], "min_length": counts[2],
            "max_length": counts[3], "mean_nonempty_length": counts[4], "validated": True,
            "source_mask_order": SOURCE_NAMES}


def run_experiments(con, work: Path, config: dict, cutoff: int) -> dict:
    settings = config["fusion"]
    target_labels(con, config["index"])
    total, positive_count, sha = con.execute("""
        SELECT count(*),
            (SELECT count(DISTINCT request_id) FROM target_labels),
            sha256(string_agg(request_id,',' ORDER BY request_id)) FROM requests
        """).fetchone()
    results = {}

    def experiment(name, sources, method="priority"):
        row, resources = profile(lambda: measure(con, sources, method, settings, total))
        results[name] = {**row, **resources,"sources":sources,"method":method}
        print(f"{name}: Recall@100 {row['positive']['recall_at_100']:.6f}, "
              f"Recall@300 {row['positive']['recall_at_300']:.6f}", flush=True)

    experiment("baseline", BASE)
    for source in SOURCE_NAMES[2:]:
        experiment("plus_"+source, [*BASE, source])
    best_cf = max(("cf_binary", "cf_weighted", "cf_bm25"),
                  key=lambda mode: results["plus_"+mode]["positive"]["recall_at_100"])
    best_covis = max(("covisit", "covisit_short"), key=lambda mode: results["plus_"+mode]["positive"]["recall_at_100"])
    combined = [*BASE,best_covis,"transition","multi",best_cf,"cold"]
    for method in ("priority","rrf","weighted","quota","priority_multi"):
        experiment("combined_"+method, combined, method)
    winner = max(("priority","weighted","quota","priority_multi"), key=lambda method: (
        results["combined_"+method]["positive"]["recall_at_300"],
        results["combined_"+method]["positive"]["recall_at_100"],
        results["combined_"+method]["positive"]["ndcg_at_10"],
    ))
    reference = results["baseline"]["positive"]
    for result in results.values():
        result["recall_gain"] = {}
        for k in K_VALUES:
            key = f"recall_at_{k}"
            absolute = result["positive"][key]-reference[key]
            result["recall_gain"][str(k)] = {
                "absolute": absolute, "relative": absolute/reference[key] if reference[key] else None,
            }
    save_json(work / "validation_experiments.json", {"experiments": results, "winner": winner})
    expected_covered = round(results["combined_"+winner]["candidate_coverage"]*total)
    pool, pool_profile = profile(lambda: export_pool(con, work, combined, winner, settings, cutoff, expected_covered))
    return {"config": config, "experiments": results, "best_cf": best_cf, "best_covis": best_covis, "winner": winner,
            "candidate_pool": {**pool, **pool_profile,"mean_length_all":pool["rows"]/total},
            "validation": {"requests":total,"positive_requests":positive_count,"request_ids_sha256":sha}}


def build_fixed_pool(con, work: Path, config: dict, cutoff: int, selection: dict) -> dict:
    method, sources = selection["method"], selection["sources"]
    total, positive, sha = con.execute("""
        SELECT count(*), (SELECT count(DISTINCT request_id) FROM targets),
            sha256(string_agg(request_id, ',' ORDER BY request_id)) FROM requests
        """).fetchone()
    pool, resources = profile(lambda: export_pool(con, work, sources, method, config["fusion"], cutoff))
    return {"config": config, "winner": method,
            "experiments": {f"combined_{method}": {"sources": sources, "method": method}},
            "candidate_pool": {**pool, **resources, "mean_length_all": pool["rows"] / total},
            "validation": {"requests": total, "positive_requests": positive, "request_ids_sha256": sha}}
