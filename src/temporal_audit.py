import hashlib
import json
from pathlib import Path

import duckdb

from src.ranking_data import TRAIN_SPLITS, load_config, original_split, ranking_directory, retrieval_protocol
from src.temporal import HOUR_US


def verify_windows(cutoffs: dict, duration: int) -> bool:
    ordered = sorted(cutoffs.values())
    return all(a+duration<=b for a,b in zip(ordered,ordered[1:]))


def recompute_targets(con, cutoff: int, duration: int):
    con.execute("""
        CREATE OR REPLACE TEMP TABLE independent_targets AS
        WITH first_messages AS (
            SELECT h.user_id,h.item_id,min(h.event_time_offset_us) AS first_time
            FROM history h
            SEMI JOIN (SELECT DISTINCT user_id FROM audit_requests) u USING(user_id)
            WHERE h.event_type='first_text_message' AND h.event_time_offset_us<?
            GROUP BY h.user_id,h.item_id
        )
        SELECT q.request_id,m.item_id
        FROM audit_requests q JOIN first_messages m USING(user_id)
        JOIN catalog anchor ON anchor.item_id=q.anchor_item_id
        JOIN catalog item ON item.item_id=m.item_id
        WHERE m.first_time>=? AND m.item_id<>q.anchor_item_id
          AND item.microcat_id=anchor.microcat_id AND item.region_id=anchor.region_id
        """,[cutoff+duration,cutoff])


def compare_truth(con, cutoff: int, duration: int, sample: int):
    con.execute("""
        CREATE TEMP TABLE audit_requests AS SELECT *
        FROM requests ORDER BY hash(request_id,181),request_id LIMIT ?
        """,[sample])
    recompute_targets(con,cutoff,duration)
    row = con.execute("""
        WITH stored AS (SELECT t.* FROM targets t SEMI JOIN audit_requests a USING(request_id))
        SELECT (SELECT count(*) FROM audit_requests),
            (SELECT count(*) FROM independent_targets),
            (SELECT count(*) FROM stored),
            (SELECT count(*) FROM stored ANTI JOIN independent_targets USING(request_id,item_id)),
            (SELECT count(*) FROM independent_targets ANTI JOIN stored USING(request_id,item_id)),
            (SELECT count(*) FROM targets)-(SELECT count(DISTINCT (request_id,item_id)) FROM targets),
            (SELECT count(*) FROM user_events WHERE event_time_offset_us>=?)
        """,[cutoff]).fetchone()
    return dict(zip(("requests_sampled","recomputed_pairs","cached_pairs","unexpected_cached",
                     "missing_cached","duplicate_cached_targets","future_user_events"),row))


def request_distribution(con, cutoff):
    con.execute("""
        CREATE TEMP TABLE distribution AS
        WITH participants AS (SELECT DISTINCT user_id FROM requests),
        buyer AS (
            SELECT h.user_id,count(*) AS user_events,count(DISTINCT h.item_id)
                FILTER(WHERE event_type='view') AS viewed_items,
                count(*) FILTER(WHERE event_type='first_text_message') AS messages,
                count(*) FILTER(WHERE event_type='favorite') AS favorites
            FROM past h SEMI JOIN participants p USING(user_id) GROUP BY h.user_id
        ), anchors AS (
            SELECT h.item_id,count(*) AS anchor_events FROM past h
            SEMI JOIN (SELECT DISTINCT anchor_item_id AS item_id FROM requests) a USING(item_id)
            GROUP BY h.item_id
        ), group_size AS (
            SELECT microcat_id,region_id,count(*) AS catalog_size FROM catalog GROUP BY ALL
        ), exclusions AS (
            SELECT b.user_id,c.microcat_id,c.region_id,count(*) AS n
            FROM blocked b JOIN catalog c USING(item_id) GROUP BY ALL
        )
        SELECT q.*,count(*) OVER (PARTITION BY q.user_id) AS requests_per_user,
            (? - q.anchor_view_offset_us)/3600000000.0 AS anchor_age_hours,
            coalesce(a.anchor_events,0) AS anchor_events,
            s.catalog_size-coalesce(b.n,0)-(a_block.item_id IS NULL)::INT AS eligible_items,
            coalesce(p.user_events,0) AS user_events,coalesce(p.viewed_items,0) AS viewed_items,
            coalesce(p.messages,0) AS messages,coalesce(p.favorites,0) AS favorites
        FROM requests q LEFT JOIN buyer p USING(user_id)
        LEFT JOIN anchors a ON q.anchor_item_id=a.item_id
        LEFT JOIN group_size s USING(microcat_id,region_id)
        LEFT JOIN exclusions b USING(user_id,microcat_id,region_id)
        LEFT JOIN blocked a_block ON q.user_id=a_block.user_id AND q.anchor_item_id=a_block.item_id
        """,[cutoff])
    fields = ("user_events","viewed_items","messages","favorites","requests_per_user",
              "anchor_age_hours","anchor_events","eligible_items")
    values = con.execute("SELECT "+",".join(f"quantile_cont({f},[0.1,0.5,0.9])" for f in fields)
                         +" FROM distribution").fetchone()
    result = dict(zip(fields,values))
    for field in ("microcat_id","region_id"):
        result[field] = {str(k):v for k,v in con.execute(f"""
            SELECT {field},count(*)::DOUBLE/(SELECT count(*) FROM distribution)
            FROM distribution GROUP BY {field}
            """).fetchall()}
    return result


def public_selection(con):
    con.execute("""
        CREATE TEMP TABLE public_universe AS
        SELECT user_id,item_id AS anchor_item_id,max(event_time_offset_us) AS anchor_view_offset_us
        FROM past WHERE event_type='view' AND event_time_offset_us>=-21600000000 GROUP BY ALL;
        CREATE TEMP VIEW extra AS SELECT * FROM 'data/raw/requests_extra.parquet';
        """)
    return dict(zip(("all_viewed_pairs","extra_requests","extra_users","extra_latest_pair_matches",
                     "public_missing_in_extra","public_users","public_last_user_view_matches"),
                    con.execute("""
        SELECT (SELECT count(*) FROM public_universe),(SELECT count(*) FROM extra),
            (SELECT count(DISTINCT user_id) FROM extra),
            (SELECT count(*) FROM extra e SEMI JOIN public_universe p
              USING(user_id,anchor_item_id,anchor_view_offset_us)),
            (SELECT count(*) FROM requests q ANTI JOIN extra e
              USING(request_id,user_id,anchor_item_id,anchor_view_offset_us)),
            (SELECT count(DISTINCT user_id) FROM requests),
            (SELECT count(*) FROM requests q JOIN (
                SELECT user_id,max(anchor_view_offset_us) AS anchor_view_offset_us
                FROM public_universe GROUP BY user_id
             ) p USING(user_id,anchor_view_offset_us))
        """).fetchone()))


def duplicate_positive_sets(con):
    return dict(zip(("positive_requests","user_target_sets","requests_with_shared_set","duplicates"),
                    con.execute("""
        WITH by_request AS (
            SELECT r.user_id,t.request_id,list(t.item_id ORDER BY t.item_id) AS items
            FROM targets t JOIN requests r USING(request_id) GROUP BY r.user_id,t.request_id
        ), sets AS (SELECT user_id,items,count(*) AS n FROM by_request GROUP BY user_id,items)
        SELECT sum(n),count(*),sum(n) FILTER(WHERE n>1),sum(n-1) FROM sets
        """).fetchone()))


def historical_catalog_diagnostic(con,cutoff,duration):
    row = con.execute("""
        WITH anchor_at_view AS (
            SELECT q.request_id,q.user_id,q.anchor_item_id,h.microcat_id,h.region_id
            FROM requests q JOIN history h ON q.user_id=h.user_id AND q.anchor_item_id=h.item_id
                AND q.anchor_view_offset_us=h.event_time_offset_us AND h.event_type='view'
            QUALIFY row_number() OVER (PARTITION BY q.request_id ORDER BY h.microcat_id,h.region_id)=1
        ), historic_matches AS (
            SELECT DISTINCT q.request_id,m.item_id
            FROM anchor_at_view q JOIN history m USING(user_id)
            ANTI JOIN blocked b ON q.user_id=b.user_id AND m.item_id=b.item_id
            WHERE m.event_type='first_text_message' AND m.event_time_offset_us>=?
              AND m.event_time_offset_us<? AND m.item_id<>q.anchor_item_id
              AND m.microcat_id=q.microcat_id AND m.region_id=q.region_id
        )
        SELECT (SELECT count(*) FROM anchor_at_view),count(*),
            count(*) FILTER(WHERE c.item_id IS NULL),
            count(*) FILTER(WHERE t.item_id IS NULL AND c.item_id IS NOT NULL),
            count(*) FILTER(WHERE t.item_id IS NOT NULL)
        FROM historic_matches h LEFT JOIN catalog c USING(item_id)
        LEFT JOIN targets t ON h.request_id=t.request_id AND h.item_id=t.item_id
        """,[cutoff,cutoff+duration]).fetchone()
    return dict(zip(("requests_with_event_anchor","event_metadata_target_pairs","target_item_absent_in_snapshot",
                     "other_exclusions_under_snapshot","in_both"),row))


def verify_incumbent() -> dict:
    from src.ranked_inference import load_selection

    ranking = json.loads(Path("reports/ranking_summary.json").read_text(encoding="utf-8"))
    frozen,booster,_,_ = load_selection(Path("artifacts/ranking"))
    outputs = {}
    for role,expected in (("baseline",ranking["comparison"]["baseline_csv_sha256"]),
                          ("ranking",ranking["evaluation"]["submission"]["sha256"])):
        file = Path("artifacts")/role/"answer.csv"
        actual = hashlib.sha256(file.read_bytes()).hexdigest()
        if actual!=expected:
            raise ValueError(f"Original {role} CSV hash differs")
        outputs[role] = actual
    if frozen!=ranking["selected"] or frozen["features"]!=booster.feature_name():
        raise ValueError("Current runtime model does not match the previously evaluated manifest")
    return {"csv":outputs,"model_sha256":hashlib.sha256(Path(frozen["model"]).read_bytes()).hexdigest(),
            "model_path":frozen["model"]}


def validate_audit(result: dict):
    for row in result["labels"].values():
        if any(row[key] for key in ("unexpected_cached","missing_cached","duplicate_cached_targets","future_user_events")):
            raise ValueError("Temporal label audit failed")
    if not result["nonoverlapping_target_windows"] or not result["frozen_retrieval_matches"]:
        raise ValueError("Temporal or inference provenance audit failed")
    if any(row["rows"]!=row["unique_keys"] or row["bad_labels"] or row["group_runs"]!=row["groups"]
           for row in result["fit_blocks"].values()):
        raise ValueError("Fit label, key or contiguous-group audit failed")
    if result["validation_retrieval_checks"]["future_graph_events"] or result["validation_retrieval_checks"]["sample_bad_pairs"]:
        raise ValueError("Candidate provenance audit failed")


def require_audit(work: Path):
    audit = json.loads((work/"audit.json").read_text(encoding="utf-8"))
    if audit.get("status")!="passed":
        raise ValueError("Run and pass the temporal audit first")
    validate_audit(audit)
    if verify_incumbent()!=audit["incumbent"]:
        raise ValueError("The audit no longer matches the incumbent")
    return audit


def audit(work: Path, sample: int):
    temporal = load_config(Path("configs/baseline.toml"))["temporal"]
    cutoffs = temporal["hours_before_cutoff"]
    nonoverlap = verify_windows({k:-v for k,v in cutoffs.items()},temporal["target_hours"])
    duration = temporal["target_hours"]*HOUR_US
    result = {"nonoverlapping_target_windows":nonoverlap,"labels":{},"distributions":{}}
    for role in (*TRAIN_SPLITS,"validation","submission"):
        path,cutoff,_,_,_ = original_split(role)
        with duckdb.connect(str(path),read_only=True) as con:
            con.execute("SET threads=4; SET memory_limit='4GB'")
            con.execute("SET temp_directory=?",[str(work/"spill_audit")])
            if role!="submission":
                result["labels"][role] = compare_truth(con,cutoff,duration,sample)
            if role in ("validation","submission"):
                result["distributions"][role] = request_distribution(con,cutoff)
            if role=="submission":
                result["selection"] = public_selection(con)
            if role=="validation":
                result["shared_target_sets"] = duplicate_positive_sets(con)
                result["catalog_diagnostic"] = historical_catalog_diagnostic(con,cutoff,duration)
                result["missing_anchor_metadata"] = con.execute("""
                    SELECT count(*) FILTER (WHERE microcat_id IS NULL),count(*) FILTER(WHERE region_id IS NULL)
                    FROM requests
                    """).fetchone()
        print(f"Audit {role} complete",flush=True)
    public = result["distributions"]["submission"]
    validation = result["distributions"]["validation"]
    result["total_variation"] = {name:sum(abs(public[name].get(k,0)-validation[name].get(k,0))
                                         for k in set(public[name])|set(validation[name]))/2
                                 for name in ("microcat_id","region_id")}
    ranking = json.loads(Path("reports/ranking_summary.json").read_text(encoding="utf-8"))
    frozen = ranking["selected"]
    keys = ("catalog","history","requests")
    result["raw_identity"] = {name:(Path("data/raw")/f"{name}.parquet").stat().st_size for name in keys}
    retrieval,files,protocol = retrieval_protocol()
    result["frozen_retrieval_matches"] = frozen["retrieval_protocol"]==json.loads(json.dumps(protocol))
    result["incumbent"] = verify_incumbent()
    result["prior_output_integrity"] = result["incumbent"]["csv"]
    with duckdb.connect(str(Path(retrieval["work_dir"])/"retrieval.duckdb"),read_only=True) as db:
        future_graph_events = db.execute("SELECT count(*) FROM graph_events WHERE event_time_offset_us>=?",
                                         [protocol["cutoff_us"]]).fetchone()[0]
    with duckdb.connect(str(original_split("validation")[0]),read_only=True) as db:
        checks = db.execute("""
            WITH sampled AS (
                SELECT p.* FROM read_parquet(?) p WHERE hash(request_id,181)%50=0
            )
            SELECT count(*),count(*) FILTER(WHERE
                q.request_id IS NULL OR c.item_id IS NULL OR c.region_id IS NULL OR q.region_id IS NULL
                OR c.region_id<>q.region_id OR c.microcat_id<>q.microcat_id
                OR q.anchor_item_id=p.candidate_item_id OR b.item_id IS NOT NULL)
            FROM sampled p LEFT JOIN requests q USING(request_id)
            LEFT JOIN catalog c ON c.item_id=p.candidate_item_id
            LEFT JOIN blocked b ON b.user_id=q.user_id AND b.item_id=p.candidate_item_id
            """,[[str(p) for p in files]]).fetchone()
    result["validation_retrieval_checks"] = dict(zip(("sample_pairs","sample_bad_pairs","future_graph_events"),
                                                    (*checks,future_graph_events)))
    result["fit_blocks"] = {}
    for role in (*TRAIN_SPLITS,"validation"):
        root = ranking_directory(Path("artifacts/ranking"),role)[0]
        expected = ranking["split_stats"][role]["file_bytes"]
        files = [p for p in root.glob("fit_*.parquet") if p.stat().st_size==expected]
        if len(files)!=1:
            raise ValueError(f"Expected one frozen fit file for {role}")
        source,_,_,_,_ = original_split(role)
        with duckdb.connect(str(source),read_only=True) as con:
            con.execute("SET threads=4; SET memory_limit='4GB'")
            row = con.execute("""
                WITH physical AS (
                    SELECT *,lag(request_id) OVER (ORDER BY file_row_number) AS previous
                    FROM read_parquet(?,file_row_number=true)
                )
                SELECT count(*),count(DISTINCT (p.split,p.request_id,p.candidate_item_id)),
                    count(DISTINCT (p.split,p.request_id)),
                    count(*) FILTER(WHERE p.label<>(t.item_id IS NOT NULL)::INT),sum(p.label),
                    count(*) FILTER(WHERE p.previous IS DISTINCT FROM p.request_id)
                FROM physical p LEFT JOIN targets t
                    ON p.request_id=t.request_id AND p.candidate_item_id=t.item_id
                """,[str(files[0])]).fetchone()
        result["fit_blocks"][role] = {**dict(zip(("rows","unique_keys","groups","bad_labels","positives","group_runs"),row)),
                                       "path":str(files[0]),"sha256":hashlib.sha256(files[0].read_bytes()).hexdigest()}
    return result
