from pathlib import Path

import numpy as np

from src.als_retrieval import fit_als, merge_sources
from src.als_signals import ALS_SOURCES, Embeddings, request_context, retrieve, score_pairs
from src.optimization_ranking import frozen_training, frozen_path, paired_users, user_ids
from src.rank_learning import fit_blocks, ordered_lists, positions
from src.ranking_data import load_config, original_split
from src.ranking_experiments import rank_metrics, truth_for
from src.retrieval_experiments import save_json
from src.retrieval_profile import profile
from src.vector_benchmark import latency_summary, vector_benchmark


def evaluate_vectors(work: Path, config: dict, use_faiss=True):
    source,cutoff,*_ = original_split("validation")
    root,fit = fit_als(work,cutoff,config["als"])
    embeddings = Embeddings(root)
    import lightgbm as lgb
    from src.ranking_features import feature_schema

    valid = fit_blocks([frozen_path("validation")],spill=work/"fit_spill")
    truth,total = truth_for("validation")
    pools = ordered_lists(valid,valid.heuristic,300)
    frozen = frozen_training()["selected"]
    booster = lgb.Booster(model_file=frozen["model"])
    columns = [list(feature_schema()).index(name) for name in frozen["features"]]
    base_rank = positions(booster.predict(valid.x[:,columns],num_threads=8),valid.group_ids,valid.items)
    context = request_context(source,cutoff,load_config(Path("configs/retrieval.toml"))["index"],truth)
    (candidates,sizes,latencies,representatives),search = profile(lambda:retrieve(
        embeddings,context,config["als"]["top_k"]))
    timings = {}
    for band,condition in (("small",lambda n:n<5000),("medium",lambda n:5000<=n<100000),
                           ("large",lambda n:n>=100000)):
        per_query = [row["seconds"]/row["queries"] for row in latencies if condition(row["size"])
                     for _ in range(row["queries"])]
        if per_query:
            timings[band] = latency_summary(per_query)
    base = rank_metrics(truth,pools,pools,total,300)
    scores = {"existing":base}
    for mode in (*ALS_SOURCES,"combined"):
        chosen = [mode] if mode!="combined" else ALS_SOURCES
        merged = {req:merge_sources(pools.get(req,()),[candidates[m].get(req,()) for m in chosen],20,300) for req in truth}
        result = rank_metrics(truth,merged,merged,total,300)
        result["added_target_pairs"] = sum(len((truth[q]&set(merged[q]))-set(pools.get(q,()))) for q in truth)
        result["lost_target_pairs"] = sum(len((truth[q]&set(pools.get(q,())))-set(merged[q])) for q in truth)
        result["delta_recall_at_300"] = result["candidate_recall_at_300"]-base["candidate_recall_at_300"]
        result["delta_oracle"] = result["oracle"]["positive"]-base["oracle"]["positive"]
        scores[mode] = result
    pairs = score_pairs(embeddings,context,valid.requests,valid.items)
    base_lists = ordered_lists(valid,base_rank)
    diagnostic = {}
    for col,name in enumerate(("anchor_cosine","user_dot","seed_max","seed_mean")):
        finite = np.isfinite(pairs[:,col])
        # A fixed lightweight diagnostic, using order rather than incompatible vector scores.
        score = np.where(finite,pairs[:,col],-np.inf)
        derived = positions(score,valid.group_ids,valid.items)
        ordinals = -(.9*base_rank+.1*np.where(finite,derived,base_rank))
        combined = positions(ordinals,valid.group_ids,valid.items)
        result = rank_metrics(truth,ordered_lists(valid,combined),pools,total,300)
        result["coverage"] = float(finite.mean())
        result["bootstrap"] = paired_users(base_lists,ordered_lists(valid,combined),truth,user_ids(),2000)
        diagnostic[name] = result
    raw = {"fit":fit,"search":search,"group_count":len(sizes),"query_scope":"all 2177 positive validation requests",
           "amortized_exact_latency":timings,"sources":scores,"fixed_pool_signal_diagnostic":diagnostic}
    raw["exact_benchmark"] = vector_benchmark(representatives,config["als"]["top_k"],use_faiss)
    raw["status"] = "complete"
    save_json(work/"als_validation.json",raw)
    return raw
