import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np

from src.experiments import check_submission
from src.rank_learning import groups_for, positions
from src.ranking_blocks import load_pool_block
from src.ranking_data import load_config, open_ranking_slice, retrieval_protocol
from src.ranking_experiments import rank_metrics, truth_for
from src.ranking_features import build_feature_stats, feature_query, feature_schema
from src.ranking_metrics import evaluate_rankings, oracle_ndcg
from src.retrieval_experiments import save_json
from src.retrieval_profile import profile


def load_selection(work: Path):
    manifest = json.loads((work/"training_manifest.json").read_text(encoding="utf-8"))
    run = Path(manifest["run"])
    result = json.loads(Path(manifest["summary"]).read_text(encoding="utf-8"))
    frozen = result["selected"]
    booster = lgb.Booster(model_file=frozen["model"])
    saved = json.loads((run/"feature_schema.json").read_text(encoding="utf-8"))
    if saved["columns"] != feature_schema() or saved["model_order"] != booster.feature_name():
        raise ValueError("Frozen feature schema or order differs from inference")
    if frozen["retrieval_config"] != load_config(Path("configs/retrieval.toml")):
        raise ValueError("Retrieval settings differ from the frozen ranker")
    if frozen["retrieval_protocol"] != json.loads(json.dumps(retrieval_protocol()[2])):
        raise ValueError("Retrieval method, sources or pool identity differ from the frozen ranker")
    if frozen["baseline_config"] != load_config(Path("configs/baseline.toml")):
        raise ValueError("Temporal or baseline settings differ from the frozen ranker")
    return frozen,booster,run,result


def score_block(con, cutoff: int, booster, settings: dict, repeat: bool, supplemental=None):
    used = [name for name,gain in zip(booster.feature_name(),booster.feature_importance()) if gain>0]
    use_model = settings["use_model"]
    extra_names, extra_features = supplemental if supplemental is not None else ((),None)
    if not use_model:
        used = []
    projected = [name for name in used if name not in extra_names]
    projection = ",".join(f"cast({name} AS FLOAT) AS {name}" for name in projected)
    extra = f",{projection}" if projection else ""
    relation = con.sql(f"""
        SELECT request_id,candidate_item_id,fusion_rank{extra}
        FROM ({feature_query(cutoff)}) WHERE fusion_rank<={int(settings['depth'])}
        ORDER BY request_id,fusion_rank
        """)
    if relation.columns != ["request_id","candidate_item_id","fusion_rank",*projected]:
        raise ValueError("Unexpected inference feature projection")
    requests, items, prior, scores, repeated = [],[],[],[],[]
    duration = 0.0
    expected_names = booster.feature_name()
    indices = [expected_names.index(name) for name in projected]
    extra_indices = [expected_names.index(name) for name in extra_names]
    with relation.to_arrow_reader(batch_size=65536) as reader:
        for batch in reader:
            batch_requests = batch.column(0).to_pylist()
            batch_items = batch.column(1).to_numpy(zero_copy_only=False)
            requests.extend(batch_requests)
            items.append(batch_items)
            prior.append(batch.column(2).to_numpy(zero_copy_only=False))
            if use_model:
                matrix = np.zeros((batch.num_rows,len(expected_names)),dtype=np.float32)
                for column,index in enumerate(indices,3):
                    matrix[:,index] = batch.column(column).to_numpy(zero_copy_only=False)
                if extra_features is not None:
                    matrix[:,extra_indices] = extra_features(batch_requests,batch_items)
                start = perf_counter()
                scores.append(booster.predict(matrix,num_threads=settings["parameters"]["n_jobs"]))
                duration += perf_counter()-start
                if repeat:
                    repeated.append(booster.predict(matrix,num_threads=settings["parameters"]["n_jobs"]))
    expected = con.execute("SELECT count(*) FROM feature_pool WHERE rank<=?", [settings["depth"]]).fetchone()[0]
    if len(requests)!=expected:
        raise ValueError(f"Feature join changed row count: {len(requests)} vs {expected}")
    if not requests:
        return {},{},0,0.0,{}
    request_ids,item_ids,heuristic = np.asarray(requests),np.concatenate(items),np.concatenate(prior)
    groups = groups_for(requests,np.zeros(len(requests),dtype=np.uint8))
    group_ids = np.repeat(np.arange(len(groups),dtype=np.int32),groups)
    alpha = settings["blend_model_weight"]

    def ranks(prediction):
        rank = positions(np.concatenate(prediction),group_ids,item_ids) if use_model else heuristic
        if use_model and alpha<1:
            rank = positions(-(alpha*rank+(1-alpha)*heuristic),group_ids,item_ids)
        return rank

    ranking = ranks(scores)
    second_ranks = ranks(repeated) if repeat else None
    if repeat and not np.array_equal(ranking,second_ranks):
        raise ValueError("Repeated prediction produced different ranks")
    out,baseline,replica = {},{},{}
    for pos,source in ((ranking,out),(heuristic,baseline),(second_ranks,replica)):
        if pos is None:
            continue
        keep = np.flatnonzero(pos<=10)
        order = np.lexsort((pos[keep],group_ids[keep]))
        for i in keep[order]:
            source.setdefault(str(request_ids[i]),[]).append(int(item_ids[i]))
    return out,baseline,len(requests),duration,replica


def segment_truth(con, truth: dict) -> dict:
    segments = {name:{} for name in ("viewed","new_other","cold","rare","one_target","multiple_targets",
                                      "small_group","large_group")}
    rows = con.execute("""
        SELECT t.request_id,t.item_id,coalesce(ui.views,0)>0 AS viewed,
            ui.events IS NULL AND i.events IS NOT NULL AS new_other,
            i.events IS NULL AS cold,coalesce(i.events BETWEEN 1 AND 5,false) AS rare,
            coalesce(c.eligible_items<=5000,false),coalesce(c.eligible_items>=100000,false)
        FROM targets t JOIN requests r USING(request_id)
        LEFT JOIN ui_stats ui ON r.user_id=ui.user_id AND t.item_id=ui.item_id
        LEFT JOIN item_stats i ON t.item_id=i.item_id
        LEFT JOIN request_context c USING(request_id)
        """).fetchall()
    for req,item,*flags in rows:
        values = [*flags[:4],len(truth[req])==1,len(truth[req])>1,*flags[4:]]
        for pair,include in zip(segments.items(),values):
            if include:
                pair[1].setdefault(req,set()).add(item)
    return segments


def infer(work: Path, split: str, memory: str, threads: int):
    selected,booster,run,training = load_selection(work)
    truth,total = truth_for(split) if split!="submission" else ({},0)
    started = perf_counter()
    con, _, cutoff, resources = open_ranking_slice(work,split,memory,threads)
    with con:
        _, resources["aggregates"] = profile(lambda: build_feature_stats(con,cutoff,reuse=True))
        rankings, heuristic, pools, repeated = {},{},{},{}
        score_seconds = n_rows = 0
        def all_blocks():
            nonlocal n_rows,score_seconds
            for bucket in range(8):
                load_pool_block(con,split,bucket)
                phase,prior,rows,seconds,second = score_block(con,cutoff,booster,selected,split=="submission")
                if rankings.keys() & phase.keys():
                    raise ValueError("A request was split across feature blocks")
                rankings.update(phase)
                heuristic.update(prior)
                repeated.update(second)
                n_rows += rows
                score_seconds += seconds
                if truth:
                    pools.update(con.execute("""
                        SELECT p.request_id,list(p.candidate_item_id ORDER BY p.rank)
                        FROM feature_pool p SEMI JOIN targets USING(request_id) GROUP BY p.request_id
                        """).fetchall())
                print(f"{split} ranked block {bucket+1}/8 ({rows} rows)",flush=True)

        _, resources["inference"] = profile(all_blocks)
        if split=="submission":
            path = work/"answer.csv"
            temp = path.with_suffix(".tmp")
            replica = path.with_suffix(".repeat.tmp")
            requests = [r[0] for r in con.execute("SELECT request_id FROM public_requests ORDER BY request_id").fetchall()]
            for candidate,ranking in ((temp,rankings),(replica,repeated)):
                with candidate.open("w",encoding="utf-8",newline="") as file:
                    writer = csv.writer(file,lineterminator="\n")
                    writer.writerow(("request_id","item_ids"))
                    writer.writerows((request," ".join(map(str,ranking.get(request,())))) for request in requests)
            result = check_submission(con,temp)
            repeated_sha = hashlib.sha256(replica.read_bytes()).hexdigest()
            if repeated_sha!=result["sha256"]:
                raise ValueError("Repeated ranking and serialization produced a different CSV")
            temp.replace(path)
            replica.unlink()
            result.update(path=str(path),deterministic=True,repeated_sha256=repeated_sha,
                          determinism_scope="repeat prediction, ranking and CSV on frozen feature blocks")
        else:
            result = rank_metrics(truth,rankings,pools,total,selected["depth"])
            result["heuristic"] = rank_metrics(truth,heuristic,pools,total,selected["depth"])
            result["depth_oracles"] = {str(depth):oracle_ndcg(truth,pools,total,depth) for depth in (50,100,200,300)}
            result["segments"] = {
                name: {"target_pairs":sum(map(len,items.values())),
                       "ranked":evaluate_rankings(items,rankings,len(items)),
                       "heuristic":evaluate_rankings(items,heuristic,len(items))}
                for name,items in segment_truth(con,truth).items()
            }
            result["candidate_coverage"] = len(rankings)/total
        result.update(cutoff_us=cutoff,scored_rows=n_rows,inference_seconds=score_seconds,
                      wall_seconds=perf_counter()-started,resources=resources)
    save_json(run/f"evaluation_{split}.json",result)
    return result
