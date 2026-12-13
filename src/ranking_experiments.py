import hashlib
import json
import shutil
from pathlib import Path
from time import perf_counter

import duckdb
import lightgbm as lgb

from src.rank_learning import blend_positions, fit_blocks, fit_ranker, groups_with_pairs, names_for, ordered_lists
from src.ranking_blocks import prepare_fit
from src.ranking_data import TRAIN_SPLITS, load_config, original_split, retrieval_protocol
from src.ranking_features import feature_schema
from src.ranking_metrics import candidate_recall, evaluate_rankings, oracle_ndcg
from src.retrieval_experiments import save_json
from src.retrieval_profile import profile


FEATURE_SETS = {
    "retrieval":("retrieval",),
    "user_item":("retrieval","user_item"),
    "item":("retrieval","user_item","item"),
    "user_context":("retrieval","user_item","item","user","context"),
    "full":("retrieval","user_item","item","user","context","anchor"),
}


def truth_for(split: str):
    source, _, count, _, _ = original_split(split)
    with duckdb.connect(str(source), read_only=True) as con:
        truth = {req:set(items) for req,items in con.execute("""
            SELECT request_id,list(item_id ORDER BY item_id) FROM targets GROUP BY request_id ORDER BY request_id
            """).fetchall()}
    return truth,count


def rank_metrics(truth, ranking, pools, total, depth):
    return {
        **evaluate_rankings(truth,ranking,total),
        "candidate_recall_at_100":candidate_recall(truth,pools,100),
        "candidate_recall_at_300":candidate_recall(truth,pools,300),
        "candidate_recall_at_rerank_depth":candidate_recall(truth,pools,depth),
        "oracle":oracle_ndcg(truth,pools,total,depth),
    }


def train_experiments(work: Path, config_path: Path, memory: str, threads: int):
    started = perf_counter()
    settings = load_config(config_path)
    paths = {}
    manifests = {}
    for role in (*TRAIN_SPLITS,"validation"):
        paths[role], manifests[role] = prepare_fit(work,role,memory,threads)
    if len({m["split"] for m in manifests.values()})!=3:
        raise ValueError("Train and validation must have distinct split keys")
    identity = hashlib.sha256(config_path.read_bytes())
    for path in paths.values():
        s = path.stat()
        identity.update(str((path,s.st_size,s.st_mtime_ns)).encode())
    for name in ("rank_learning.py","ranking_metrics.py","ranking_experiments.py"):
        identity.update((Path(__file__).parent/name).read_bytes())
    run = work / "models" / identity.hexdigest()[:16]
    run.mkdir(parents=True,exist_ok=True)
    loading = {"memory":memory,"threads":threads,"spill":run/"spill"}
    train = groups_with_pairs(fit_blocks([paths[s] for s in TRAIN_SPLITS],expected_splits=TRAIN_SPLITS,**loading))
    valid = fit_blocks([paths["validation"]],expected_splits=("validation",),**loading)
    truth,total = truth_for("validation")
    pools = ordered_lists(valid,valid.heuristic,300)
    heuristic = rank_metrics(truth,pools,pools,total,300)
    oracles = {str(depth):oracle_ndcg(truth,pools,total,depth) for depth in (50,100,200,300)}
    for row in oracles.values():
        row["heuristic_positive"] = heuristic["positive"]["ndcg_at_10"]
        row["gap_positive"] = row["positive"]-row["heuristic_positive"]
    experiments = {}

    def run_variant(name,names,params):
        manifest = run/f"{name}.json"
        model_path = run/f"{name}.txt"
        if manifest.is_file() and model_path.is_file():
            return json.loads(manifest.read_text(encoding="utf-8"))
        print(f"Training {name}: {len(train.group)} groups, {len(train.y)} rows, {len(names)} features",flush=True)
        (model,stats),resources = profile(lambda: fit_ranker(train,valid,truth,names,params,
            settings["experiment"]["checkpoint_every"],settings["experiment"]["patience_checkpoints"]))
        model.booster_.save_model(str(model_path),num_iteration=stats["best_iteration"])
        columns = [list(feature_schema()).index(name) for name in names]
        start = perf_counter()
        scores = model.booster_.predict(valid.x[:,columns],num_iteration=stats["best_iteration"],num_threads=params["n_jobs"])
        ranks = blend_positions(scores,valid,1.0)
        elapsed = perf_counter()-start
        metrics = rank_metrics(truth,ordered_lists(valid,ranks),pools,total,300)
        result = {**stats,**resources,"metrics":metrics,"inference_seconds":elapsed,
                  "parameters":params,"model":str(model_path)}
        save_json(manifest,result)
        print(f"{name}: NDCG {metrics['positive']['ndcg_at_10']:.6f}, iteration {stats['best_iteration']}",flush=True)
        return result

    for name,groups in FEATURE_SETS.items():
        experiments[name] = run_variant(name,names_for(groups),settings["model"])
    best = max(experiments,key=lambda k:experiments[k]["metrics"]["positive"]["ndcg_at_10"])
    tuned = dict(settings["model"],num_leaves=15,reg_lambda=2.0)
    experiments["tuned"] = run_variant("tuned",experiments[best]["features"],tuned)
    winner = max(experiments,key=lambda k:experiments[k]["metrics"]["positive"]["ndcg_at_10"])
    selected = experiments[winner]
    booster = lgb.Booster(model_file=selected["model"])
    columns = [list(feature_schema()).index(name) for name in selected["features"]]
    depths = {}
    for depth in settings["experiment"]["candidate_depths"]:
        data = valid if depth==300 else fit_blocks([paths["validation"]],depth,**loading)
        start = perf_counter()
        scores = booster.predict(data.x[:,columns],num_threads=selected["parameters"]["n_jobs"])
        result = {}
        for alpha in settings["experiment"]["blend_weights"]:
            ranks = blend_positions(scores,data,alpha)
            result[str(alpha)] = rank_metrics(truth,ordered_lists(data,ranks),pools,total,depth)
        depths[str(depth)] = {"variants":result,"seconds":perf_counter()-start}
    depth,alpha = max(((int(depth),float(alpha)) for depth in depths for alpha in depths[depth]["variants"]),
                      key=lambda pair:depths[str(pair[0])]["variants"][str(pair[1])]["positive"]["ndcg_at_10"])
    ranked = depths[str(depth)]["variants"][str(alpha)]
    use_model = ranked["positive"]["ndcg_at_10"]>=heuristic["positive"]["ndcg_at_10"]
    if not use_model:
        depth,alpha = 300,0.0
    model_output = run/"model.txt"
    shutil.copyfile(selected["model"],model_output)
    freeze = {
        "winner":winner,"parameters":selected["parameters"],"best_iteration":selected["best_iteration"],
        "depth":depth,"blend_model_weight":alpha,"use_model":use_model,"features":selected["features"],
        "model":str(model_output),"retrieval_config":load_config(Path("configs/retrieval.toml")),
        "baseline_config":load_config(Path("configs/baseline.toml")),
        "retrieval_protocol":json.loads(json.dumps(retrieval_protocol()[2])),
    }
    gain = sorted(zip(selected["features"],booster.feature_importance(importance_type="gain").tolist()),
                  key=lambda p:(-p[1],p[0]))
    save_json(run/"feature_schema.json",{"columns":feature_schema(),"model_order":selected["features"]})
    save_json(run/"selection.json",freeze)
    result = {"heuristic":heuristic,"oracle":oracles,"experiments":experiments,"ablation_best":best,
              "candidate_depths":depths,"selected":freeze,"gain_importance":gain,"split_stats":manifests,
              "training_wall_seconds":perf_counter()-started}
    save_json(run/"training_summary.json",result)
    save_json(work/"training_manifest.json",{"run":str(run),"summary":str(run/"training_summary.json")})
    return result
