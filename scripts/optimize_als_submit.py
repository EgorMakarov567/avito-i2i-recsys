import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import lightgbm as lgb

from src.als_rank_features import open_frozen_features
from src.als_retrieval import fit_als
from src.als_signals import ALS_FEATURES, Embeddings, request_context, score_pairs
from src.experiments import check_submission
from src.optimization_ranking import RANKING_WORK
from src.ranked_inference import load_selection, score_block
from src.ranking_blocks import load_pool_block
from src.ranking_data import load_config, original_split
from src.ranking_features import feature_schema
from src.retrieval_experiments import save_json


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def export(work: Path):
    started = perf_counter()
    prior = json.loads((work / "als_rank_comparison.json").read_text(encoding="utf-8"))["features_only"]
    path = Path(prior["model"])
    booster = lgb.Booster(model_file=str(path))
    if (booster.feature_name() != [*feature_schema(), *ALS_FEATURES]
            or booster.current_iteration() != prior["training"]["best_iteration"]):
        raise ValueError("The saved ALS ranker must use the frozen pool and the ALS feature schema")
    settings = load_config(Path("configs/optimization.toml"))["als"]
    if any(split["settings"] != settings for split in prior["als_by_split"].values()):
        raise ValueError("Public ALS settings differ from training and validation")
    frozen, _, _, _ = load_selection(RANKING_WORK)
    ranking = {**frozen, "use_model": True, "depth": 300, "blend_model_weight": 1.0}
    source, cutoff, _, request_hash, _ = original_split("submission")
    root, fit = fit_als(work, cutoff, settings)
    embeddings = Embeddings(root)
    output = work / "als_submission"
    output.mkdir(parents=True, exist_ok=True)
    answer = output / "answer.csv"
    manifest = output / "summary.json"
    model_hash = sha256(path)
    con, _ = open_frozen_features(work, "submission")
    with con:
        if answer.is_file() and manifest.is_file():
            previous = json.loads(manifest.read_text(encoding="utf-8"))
            if (previous["sha256"] != sha256(answer) or previous["model_sha256"] != model_hash
                    or previous["public_request_ids_sha256"] != request_hash or previous["als_fit"]["path"] != fit["path"]):
                raise ValueError("Existing ALS submission differs from the current inputs")
            check_submission(con, answer)
            return previous
        requests = [r[0] for r in con.execute("SELECT request_id FROM public_requests ORDER BY request_id").fetchall()]
        context = request_context(source, cutoff, frozen["retrieval_config"]["index"], requests, blocked=False)

        def features(request_ids, items):
            return score_pairs(embeddings, context, request_ids, items)

        ranks, repeated = {}, {}
        processed, prediction_seconds = 0, 0.0
        for bucket in range(8):
            load_pool_block(con, "submission", bucket)
            result, _, rows, seconds, replica = score_block(
                con, cutoff, booster, ranking, repeat=True, supplemental=(ALS_FEATURES, features))
            if ranks.keys() & result.keys():
                raise ValueError("A request was split across feature blocks")
            ranks.update(result)
            repeated.update(replica)
            processed += rows
            prediction_seconds += seconds
            print(f"Public ALS ranked block {bucket + 1}/8 ({rows} rows)", flush=True)

        partial = answer.with_suffix(".tmp")
        with partial.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(("request_id", "item_ids"))
            writer.writerows((request, " ".join(map(str, ranks.get(request, ())))) for request in requests)
        if ranks != repeated:
            raise ValueError("Repeated ALS prediction produced different results")
        checked = check_submission(con, partial)
        if processed != con.execute("SELECT count(*) FROM candidate_pool").fetchone()[0]:
            raise ValueError("The full public candidate pool was not scored")
        if answer.is_file() and sha256(answer) != checked["sha256"]:
            raise ValueError("The newly checked export differs from the existing answer.csv")
        if not answer.is_file():
            partial.replace(answer)
        summary = {**checked, "path": answer.as_posix(), "model": path.as_posix(), "model_sha256": model_hash,
                   "public_request_ids_sha256": request_hash, "cutoff_us": cutoff, "als_fit": fit,
                   "scored_rows": processed, "deterministic": True, "prediction_seconds": prediction_seconds,
                   "wall_seconds": perf_counter() - started, "validation": prior["metrics"],
                   "bootstrap_vs_incumbent": prior["bootstrap"]}
        save_json(manifest, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Export a separately checked ALS-feature answer.csv")
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/optimization"))
    result = export(parser.parse_args().work_dir)
    print(json.dumps({key: result[key] for key in ("path", "requests", "recommendations", "sha256", "wall_seconds")}))


if __name__ == "__main__":
    main()
