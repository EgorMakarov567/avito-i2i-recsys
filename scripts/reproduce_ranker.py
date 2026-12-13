import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.als_rank_features import join_blocks
from src.als_retrieval import fit_als
from src.als_signals import ALS_FEATURES, Embeddings, request_context, score_pairs
from src.optimization_ranking import RANKING_WORK
from src.rank_learning import fit_blocks, fit_ranker, groups_with_pairs, ordered_lists, positions
from src.ranking_blocks import prepare_fit
from src.ranking_data import TRAIN_SPLITS, load_config, original_split, retrieval_protocol
from src.ranking_experiments import rank_metrics, truth_for
from src.ranking_features import feature_schema
from src.retrieval_experiments import save_json


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def final_retrieval(config):
    retrieval, _, protocol = retrieval_protocol()
    if (any(protocol[key] != config["retrieval"][key] for key in ("method", "sources"))
            or protocol["pool_rows"] != config["reference"]["validation_candidates"]):
        raise ValueError("Candidate pool differs from the frozen final configuration")
    return retrieval["config"]["index"]


def reproduce(work: Path, config: dict, memory: str, threads: int):
    index = final_retrieval(config)
    als_settings = config["als"]
    manifest = work / "final_ranker.json"
    if manifest.is_file():
        result = json.loads(manifest.read_text(encoding="utf-8"))
        if (result["config"] != config or result["als_settings"] != als_settings or result["index"] != index
                or sha256(result["model"]) != result["model_sha256"]):
            raise ValueError("Existing final ranker differs from the frozen configuration")
        return result

    work.mkdir(parents=True, exist_ok=True)
    prepared, factors = {}, {}
    for role in (*TRAIN_SPLITS, "validation"):
        data_path, _ = prepare_fit(RANKING_WORK, role, memory, threads)
        source, cutoff, *_ = original_split(role)
        root, factors[role] = fit_als(work, cutoff, als_settings)
        data = fit_blocks([data_path], expected_splits=(role,), memory=memory, threads=threads, spill=work / "fit_spill")
        context = request_context(source, cutoff, index, np.unique(data.requests).tolist(), blocked=False)
        extra = score_pairs(Embeddings(root), context, data.requests, data.items)
        data.x = np.column_stack((data.x, extra))
        prepared[role] = data

    train = groups_with_pairs(join_blocks([prepared[role] for role in TRAIN_SPLITS]))
    valid = prepared["validation"]
    truth, total = truth_for("validation")
    reference = config["reference"]
    if (len(train.y), len(train.group), int(train.y.sum()), total, len(truth)) != (
            reference["training_rows"], reference["training_groups"], reference["training_positives"],
            reference["validation_requests"], reference["positive_validation_requests"]):
        raise ValueError("Training or validation cohort differs from the reference")
    features = [*feature_schema(), *ALS_FEATURES]
    checkpoint = config["checkpoint"]
    model, stats = fit_ranker(train, valid, truth, features, config["model"], checkpoint["every"],
                              checkpoint["patience"], feature_order=features)
    if stats["best_iteration"] != checkpoint["iteration"]:
        raise ValueError("Replayed training selected a different checkpoint")
    prediction = model.booster_.predict(valid.x, num_iteration=checkpoint["iteration"],
                                        num_threads=config["model"]["n_jobs"])
    ranking = ordered_lists(valid, positions(prediction, valid.group_ids, valid.items))
    metrics = rank_metrics(truth, ranking, ordered_lists(valid, valid.heuristic, 300), total, checkpoint["depth"])
    ndcg = metrics["positive"]["ndcg_at_10"]
    if abs(ndcg - reference["ndcg_at_10"]) > 1e-12:
        raise ValueError(f"Replayed validation NDCG differs from the reference: {ndcg:.12f}")
    with TemporaryDirectory(dir=work) as directory:
        temporary = Path(directory) / "model.txt"
        model.booster_.save_model(str(temporary), num_iteration=checkpoint["iteration"])
        digest = sha256(temporary)
        path = work / f"final_ranker_{digest[:16]}.txt"
        if path.is_file():
            if sha256(path) != digest:
                raise ValueError("A saved ranker conflicts with the reproduced model")
        else:
            temporary.replace(path)
    result = {"config": config, "index": index, "als_settings": als_settings, "als_by_split": factors,
              "model": path.as_posix(), "model_sha256": digest, "training": stats, "metrics": metrics}
    save_json(manifest, result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Reproduce the fixed ALS-feature ranker from prepared public inputs")
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/optimization"))
    parser.add_argument("--config", type=Path, default=Path("configs/final.toml"))
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    result = reproduce(args.work_dir, load_config(args.config), args.memory_limit, args.threads)
    print(json.dumps({"model": result["model"], "ndcg_at_10": result["metrics"]["positive"]["ndcg_at_10"]}))


if __name__ == "__main__":
    main()
