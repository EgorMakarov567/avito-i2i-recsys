import json
from pathlib import Path
from time import perf_counter

import duckdb
import lightgbm as lgb
import numpy as np

from src.metrics import DISCOUNTS, IDEAL_DCG
from src.rank_learning import fit_blocks, groups_with_pairs, ordered_lists, positions
from src.ranking_data import TRAIN_SPLITS, original_split, ranking_directory
from src.ranking_experiments import rank_metrics, truth_for
from src.ranking_features import feature_schema
from src.retrieval_experiments import save_json
from src.retrieval_profile import profile


RANKING_WORK = Path("artifacts/ranking")


def frozen_path(split: str):
    root = ranking_directory(RANKING_WORK,split)[0]
    previous = json.loads(Path("reports/ranking_summary.json").read_text(encoding="utf-8"))
    expected = previous["split_stats"][split]["file_bytes"]
    files = [file for file in root.glob("fit_*.parquet") if file.stat().st_size==expected]
    if len(files)!=1:
        raise ValueError(f"Expected one frozen feature block for {split}")
    return files[0]


def frozen_training():
    manifest = json.loads((RANKING_WORK/"training_manifest.json").read_text(encoding="utf-8"))
    return json.loads(Path(manifest["summary"]).read_text(encoding="utf-8"))


def user_ids():
    source,*_ = original_split("validation")
    with duckdb.connect(str(source),read_only=True) as db:
        return dict(db.execute("SELECT request_id,user_id FROM requests").fetchall())


def ndcg_query(ranking, truth):
    return sum(DISCOUNTS[i] for i,value in enumerate(ranking[:10]) if value in truth)/IDEAL_DCG[min(len(truth),10)]


def paired_users(reference: dict, experiment: dict, truth: dict, users: dict, draws: int) -> dict:
    grouped = {}
    for request in sorted(truth):
        labels = truth[request]
        if not labels:
            continue
        bundle = grouped.setdefault(users[request],[0.0,0])
        bundle[0] += ndcg_query(experiment.get(request,()),labels)-ndcg_query(reference.get(request,()),labels)
        bundle[1] += 1
    change,count = np.asarray(list(grouped.values())).T
    rng = np.random.default_rng(42)
    estimated = []
    for n in range(0,draws,100):
        indices = rng.integers(len(count),size=(min(100,draws-n),len(count)))
        estimated.extend(np.sum(change[indices],axis=1)/np.sum(count[indices],axis=1))
    return {"delta":float(change.sum()/count.sum()),"ci95":np.quantile(estimated,(.025,.975)).tolist(),
            "users":len(count),"draws":draws}


def frozen_inputs(work: Path):
    train = groups_with_pairs(fit_blocks([frozen_path(x) for x in TRAIN_SPLITS],spill=work/"fit_spill"))
    valid = fit_blocks([frozen_path("validation")],spill=work/"fit_spill")
    truth,total = truth_for("validation")
    pools = ordered_lists(valid,valid.heuristic,300)
    frozen = frozen_training()["selected"]
    booster = lgb.Booster(model_file=frozen["model"])
    columns = [list(feature_schema()).index(name) for name in frozen["features"]]
    base_score = booster.predict(valid.x[:,columns],num_threads=8)
    base_positions = positions(base_score,valid.group_ids,valid.items)
    return train,valid,truth,total,pools,frozen,base_positions


def missed_diagnostics(valid,ranks,truth):
    fields = ("fusion_rank","ui_last_view_age_hours","ui_last_favorite_age_hours","source_count",
              "item_events","item_unique_buyers","item_last_age_hours")
    names = list(feature_schema())
    positive = valid.y==1
    hit_groups = np.unique(valid.group_ids[positive & (ranks<=10)])
    missed = positive & ~np.isin(valid.group_ids,hit_groups)

    def summary(mask):
        row = {"pairs":int(mask.sum()),"requests":int(len(np.unique(valid.group_ids[mask])))}
        for field in fields:
            values = valid.x[mask,names.index(field)]
            row[field] = {"missing_fraction":float(np.mean(~np.isfinite(values))),
                          "p25_p50_p75":np.quantile(values[np.isfinite(values)],(.25,.5,.75)).tolist()
                          if np.isfinite(values).any() else []}
        row["viewed_fraction"] = float(np.mean(valid.x[mask,names.index("ui_views")]>0))
        row["sources"] = {name:float(np.mean(valid.x[mask,names.index(name)]>0))
                          for name in names if name.endswith("_present")}
        return row

    columns = [i for i,f in enumerate(feature_schema().values()) if f["group"]=="retrieval"]
    sample = valid.x[::32,columns]
    similar = []
    for j in range(len(columns)):
        for k in range(j):
            a,b = sample[:,j],sample[:,k]
            use = np.isfinite(a)&np.isfinite(b)
            if use.sum()<200 or not np.any(a[use]!=a[use][0]) or not np.any(b[use]!=b[use][0]):
                continue
            r = float(np.corrcoef(a[use],b[use])[0,1])
            if abs(r)>=.98:
                similar.append((names[columns[j]],names[columns[k]],r,int(use.sum())))
    misses = summary(missed)
    return {"missed_with_positive":misses,"ranked_positive":summary(positive & (ranks<=10)),
            "fraction_of_positive_queries":misses["requests"]/len(truth),
            "highly_correlated_pairs":len(similar),"correlation_examples":similar[:15]}


def catboost_experiments(work: Path, config: dict, state):
    from catboost import CatBoostRanker, Pool

    train,valid,truth,total,pools,frozen,base_rank = state
    reference = ordered_lists(valid,base_rank)
    users = user_ids()
    train_pool = Pool(train.x,train.y,group_id=train.group_ids,feature_names=list(feature_schema()))
    val_pool = Pool(valid.x,group_id=valid.group_ids,feature_names=list(feature_schema()))

    def score(rank):
        return rank_metrics(truth,ordered_lists(valid,rank),pools,total,300)

    def best_checkpoint(params,name):
        started = perf_counter()
        (model,profiled) = profile(lambda:CatBoostRanker(**params).fit(train_pool))
        checks = []
        best = -1
        best_step = 0
        best_ranks = None
        for stop,prediction in zip(range(25,params["iterations"]+25,25),
                                   model.staged_predict(val_pool,eval_period=25,thread_count=8)):
            rank = positions(prediction,valid.group_ids,valid.items)
            ndcg = score(rank)["positive"]["ndcg_at_10"]
            iteration = min(stop,model.tree_count_)
            checks.append((iteration,ndcg))
            if ndcg>best:
                best,best_step,best_ranks = ndcg,iteration,rank
        model.shrink(best_step)
        artifact = work/f"{name}.cbm"
        model.save_model(str(artifact))
        result = {**profiled,"wall_seconds":perf_counter()-started,"parameters":params,
                  "checkpoint":best_step,"checkpoints":checks,"model":str(artifact),
                  "metrics":score(best_ranks),"rows":len(train.y),"groups":len(train.group),
                  "positives":int(train.y.sum()),
                  "bootstrap":paired_users(reference,ordered_lists(valid,best_ranks),truth,users,
                                           config["experiment"]["bootstrap_draws"])}
        save_json(work/f"{name}.json",result)
        print(f"{name}: NDCG {best:.6f}, checkpoint {best_step}",flush=True)
        return best_ranks,result

    params = config["catboost"]
    (_, pilot) = profile(lambda:CatBoostRanker(**dict(params,iterations=25)).fit(train_pool))
    budget = config["experiment"]["catboost_budget_seconds"]
    rounds = max(50,min(params["iterations"],int(budget/max(pilot["seconds"],.1))*25))
    params = dict(params,iterations=rounds)
    print(f"CatBoost pilot {pilot['seconds']:.1f}s, planned iterations {rounds}",flush=True)
    base_cat,candidate = best_checkpoint(params,"catboost")
    tuned_ranks,tuned = best_checkpoint(dict(params,depth=5,l2_leaf_reg=8),"catboost_tuned")
    best_ranks,best_cat = max(((base_cat,candidate),(tuned_ranks,tuned)),
                              key=lambda row:row[1]["metrics"]["positive"]["ndcg_at_10"])
    ensembles = {}
    for alpha in (.25,.5,.75):
        rank = positions(-((1-alpha)*base_rank+alpha*best_ranks),valid.group_ids,valid.items)
        ensembles[str(alpha)] = {"metrics":score(rank),
                                "bootstrap":paired_users(reference,ordered_lists(valid,rank),truth,users,
                                                         config["experiment"]["bootstrap_draws"])}
    return {"lightgbm":score(base_rank),"catboost_pilot":pilot,"catboost":candidate,
            "catboost_tuned":tuned,"ensembles":ensembles,"best_cat_model":best_cat["model"],
            "diagnostics":missed_diagnostics(valid,base_rank,truth)}
