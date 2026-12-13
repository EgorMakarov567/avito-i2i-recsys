from pathlib import Path

import duckdb
import lightgbm as lgb

from scripts.retrieve import validation_inputs
from src.optimization_ranking import frozen_inputs, frozen_path, paired_users, user_ids, RANKING_WORK
from src.rank_learning import RankingData, fit_blocks, fit_ranker, groups_with_pairs, ordered_lists, positions
from src.ranking_blocks import prepare_fit
from src.ranking_data import TRAIN_SPLITS, load_config, original_split, ranking_directory
from src.ranking_experiments import rank_metrics, truth_for
from src.ranking_features import feature_schema
from src.retrieval_experiments import save_json
from src.retrieval_profile import profile
from src.validation_run import split_db


def extra_slice(work: Path, hours: int):
    config = load_config(Path("configs/baseline.toml"))
    offsets = config["temporal"]["hours_before_cutoff"]
    if hours < max(offsets.values()) + config["temporal"]["target_hours"]:
        raise ValueError("An extra training target window would overlap the original training or evaluation")
    role = f"train_{hours}h"
    offsets[role] = hours
    with split_db(Path("data/raw"),work/"temporal",config,role,"4GB",4) as (con,cutoff,_):
        path = Path(con.execute("SELECT path FROM duckdb_databases() WHERE path IS NOT NULL").fetchone()[0])
        count,sha = con.execute("SELECT count(*),sha256(string_agg(request_id,',' ORDER BY request_id)) FROM requests").fetchone()
    return role,(path,cutoff,count,sha,validation_inputs(path,cutoff,sha))


def count_redundant_groups(paths: list[Path], caches: list[Path]) -> dict:
    result = {}
    for fit,cache in zip(paths,caches):
        with duckdb.connect(str(cache),read_only=True) as db:
            prepared = db.execute("""
                WITH groups AS (
                    SELECT p.request_id,list(t.item_id ORDER BY t.item_id) AS target_items,q.user_id
                    FROM (SELECT DISTINCT request_id FROM read_parquet(?)) p
                    JOIN targets t USING(request_id) JOIN requests q USING(request_id)
                    GROUP BY p.request_id,q.user_id
                )
                SELECT count(*),count(DISTINCT (user_id,target_items)) FROM groups
                """,[str(fit)]).fetchone()
        result[cache.parent.name] = {"groups":prepared[0],"distinct_user_target_sets":prepared[1],
                                    "redundant":prepared[0]-prepared[1]}
    return result


def expanded_fit(work: Path, config: dict):
    (role,source),temporal = profile(lambda:extra_slice(work,config["experiment"]["extra_train_hours"]))
    fit,evidence = prepare_fit(work/"rank_data",role,temporal_source=source)
    save_json(work/"expanded_features.json",{"split":role,"fit":str(fit),"source":str(source[0]),
                                            "fit_stats":evidence,"temporal_resources":temporal})
    return role,source,fit,evidence


def evaluate_expansion(work: Path, role, source, fit, evidence):
    _,valid,truth,total,pools,frozen,base_rank = frozen_inputs(work)
    expanded = groups_with_pairs(fit_blocks([*[frozen_path(x) for x in TRAIN_SPLITS],fit],
                                            expected_splits=(*TRAIN_SPLITS,role),spill=work/"fit_spill"))
    names = frozen["features"]
    params = frozen["parameters"]
    (model,metrics),resources = profile(lambda:fit_ranker(expanded,valid,truth,names,params,25,4))
    file = work/"expanded_lgbm.txt"
    model.booster_.save_model(str(file),num_iteration=metrics["best_iteration"])
    columns = [list(feature_schema()).index(name) for name in names]
    pred = model.booster_.predict(valid.x[:,columns],num_iteration=metrics["best_iteration"],num_threads=8)
    expanded_top = ordered_lists(valid,positions(pred,valid.group_ids,valid.items))
    reference = ordered_lists(valid,base_rank)
    redundant = count_redundant_groups([*[frozen_path(x) for x in TRAIN_SPLITS],fit],
                                      [*[original_split(x)[0] for x in TRAIN_SPLITS],source[0]])
    result = {"metrics":rank_metrics(truth,expanded_top,pools,total,300),"training":metrics,
              "resources":resources,"model":str(file),"fit_stats":evidence,"redundant_groups":redundant,
              "bootstrap":paired_users(reference,expanded_top,truth,user_ids(),2000)}

    result["rolling_backtest"] = rolling_backtest(work,role,fit)
    save_json(work/"expanded_rank.json",result)
    print(f"Expanded NDCG {result['metrics']['positive']['ndcg_at_10']:.6f}",flush=True)
    return result


def rolling_backtest(work, role, fit):
    older = groups_with_pairs(fit_blocks([fit],spill=work/"fit_spill"))
    backtest = fit_blocks([frozen_path("train_96h")],spill=work/"fit_spill")
    backtruth,backtotal = truth_for("train_96h")
    pool_db = ranking_directory(RANKING_WORK,"train_96h")[0]/"rank.duckdb"
    with duckdb.connect(str(pool_db),read_only=True) as db:
        pools = dict(db.execute("""
            SELECT request_id,list(item_id ORDER BY rank) FROM rank_pool GROUP BY request_id
            """).fetchall())
    omitted_with_hit = [req for req in backtruth.keys()-set(backtest.requests)
                        if backtruth[req].intersection(pools.get(req,()))]
    if omitted_with_hit:
        raise ValueError("A rolling-test request with a retrieved positive is missing from the fit projection")
    # Use the project starting configuration without consulting the later validation checkpoint.
    params = load_config(Path("configs/ranking.toml"))["model"]
    names = list(feature_schema())
    previous = lgb.LGBMRanker(objective="lambdarank",verbosity=-1,
                              **params)
    _, back_resources = profile(lambda:previous.fit(older.x,older.y,group=older.group,feature_name=names))
    ranks = positions(previous.booster_.predict(backtest.x,num_threads=8),backtest.group_ids,backtest.items)
    return {"train":role,"eval":"train_96h","parameters":params,
        "metrics":rank_metrics(backtruth,ordered_lists(backtest,ranks),pools,backtotal,300),
        "heuristic":rank_metrics(backtruth,pools,pools,backtotal,300),"resources":back_resources,
        "scored_rows":len(backtest.y),"omitted_requests_with_hit":len(omitted_with_hit)}
