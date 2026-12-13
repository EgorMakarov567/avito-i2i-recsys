import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np

from src.als_retrieval import als_directory
from src.als_signals import ALS_FEATURES, Embeddings, request_context, score_pairs
from src.optimization_ranking import RANKING_WORK, frozen_path, paired_users, user_ids
from src.rank_learning import fit_blocks, ordered_lists, positions
from src.ranked_inference import load_selection
from src.ranking_data import load_config, original_split
from src.ranking_experiments import rank_metrics, truth_for
from src.ranking_features import feature_schema
from src.retrieval_experiments import save_json
from src.temporal_audit import require_audit


ALS_WEIGHT = 0.5


def positive_ndcg(metrics):
    return metrics["positive"]["ndcg_at_10"]


def blend_positions(reference, candidate, group_ids, items):
    reference_rank = positions(reference, group_ids, items)
    candidate_rank = positions(candidate, group_ids, items)
    ranking = positions(-((1 - ALS_WEIGHT) * reference_rank + ALS_WEIGHT * candidate_rank), group_ids, items)
    return reference_rank, candidate_rank, ranking


def file_hash(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def evaluate(work: Path):
    started = perf_counter()
    audit = require_audit(work)
    prior = json.loads((work / "als_rank_comparison.json").read_text(encoding="utf-8"))["features_only"]
    frozen, incumbent, _, _ = load_selection(RANKING_WORK)
    als_model = lgb.Booster(model_file=prior["model"])
    features = list(feature_schema())
    if als_model.feature_name() != [*features, *ALS_FEATURES] or frozen["depth"] != 300:
        raise ValueError("The blend requires both verified models on the same top-300 pool")
    source, cutoff, _, request_hash, _ = original_split("validation")
    als_settings = load_config(Path("configs/optimization.toml"))["als"]
    factors, _ = als_directory(work, cutoff, als_settings, 1)
    if factors != Path(prior["als_by_split"]["validation"]["path"]) or not (factors / "fit.json").is_file():
        raise ValueError("No matching saved ALS factors for this validation cutoff")
    validation = fit_blocks([frozen_path("validation")], expected_splits=("validation",))
    context = request_context(source, cutoff, frozen["retrieval_config"]["index"],
                              np.unique(validation.requests).tolist(), blocked=False)
    extra = score_pairs(Embeddings(factors), context, validation.requests, validation.items)
    incumbent_columns = [features.index(name) for name in incumbent.feature_name()]
    base_score = incumbent.predict(validation.x[:, incumbent_columns], num_threads=8)
    als_score = als_model.predict(np.column_stack((validation.x, extra)), num_threads=8)
    ranks = blend_positions(base_score, als_score, validation.group_ids, validation.items)
    truth, total = truth_for("validation")
    pools = ordered_lists(validation, validation.heuristic, 300)
    rankings = [ordered_lists(validation, rank) for rank in ranks]
    metrics = [rank_metrics(truth, ranking, pools, total, 300) for ranking in rankings]
    reports = json.loads(Path("reports/ranking_summary.json").read_text(encoding="utf-8"))
    reference_ndcg = positive_ndcg(reports["evaluation"]["validation"])
    if (total, len(truth)) != (50000, 2177) or abs(positive_ndcg(metrics[0]) - reference_ndcg) > 1e-12:
        raise ValueError("Frozen validation or incumbent NDCG differs from the verified result")
    if abs(positive_ndcg(metrics[1]) - positive_ndcg(prior["metrics"])) > 1e-12:
        raise ValueError("Frozen ALS reference NDCG differs from the verified result")
    users = user_ids()
    draws = load_config(Path("configs/optimization.toml"))["experiment"]["bootstrap_draws"]
    result = {"metrics": metrics[2], "incumbent": metrics[0], "als_only": metrics[1], "als_weight": ALS_WEIGHT,
              "bootstrap": paired_users(rankings[0], rankings[2], truth, users, draws),
              "bootstrap_vs_als": paired_users(rankings[1], rankings[2], truth, users, draws),
              "models": {"incumbent": {"path": frozen["model"], "sha256": audit["incumbent"]["model_sha256"]},
                         "als": {"path": prior["model"], "sha256": file_hash(prior["model"])}},
              "als_settings": als_settings, "validation_requests_sha256": request_hash,
              "seconds": perf_counter() - started}
    save_json(work / "final_blend_validation.json", result)
    print(json.dumps({"ndcg_at_10": positive_ndcg(metrics[2]), "bootstrap": result["bootstrap"],
                      "bootstrap_vs_als": result["bootstrap_vs_als"], "seconds": result["seconds"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Compare a fixed LightGBM rank blend on frozen validation")
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/optimization"))
    evaluate(parser.parse_args().work_dir)


if __name__ == "__main__":
    main()
