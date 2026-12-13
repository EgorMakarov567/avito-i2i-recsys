import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import lightgbm as lgb

from scripts.reproduce_ranker import final_retrieval, sha256
from src.als_rank_features import open_frozen_features
from src.als_retrieval import fit_als
from src.als_signals import ALS_FEATURES, Embeddings, request_context, score_pairs
from src.experiments import check_submission
from src.ranked_inference import score_block
from src.ranking_blocks import load_pool_block
from src.ranking_data import load_config, original_split
from src.ranking_features import feature_schema
from src.retrieval_experiments import save_json


def export(work: Path, config: dict):
    started = perf_counter()
    reference = config["reference"]
    index = final_retrieval(config)
    reproduced = work / "final_ranker.json"
    if reproduced.is_file():
        prior = json.loads(reproduced.read_text(encoding="utf-8"))
        if prior["config"] != config or prior["index"] != index or prior["als_settings"] != config["als"]:
            raise ValueError("Reproduced model settings differ from the frozen configuration")
        expected_digest = prior["model_sha256"]
    else:
        prior = json.loads((work / "als_rank_comparison.json").read_text(encoding="utf-8"))["features_only"]
        expected_digest = reference["model_sha256"]
    path = Path(prior["model"])
    model_hash = sha256(path)
    if model_hash != expected_digest or abs(prior["metrics"]["positive"]["ndcg_at_10"] - reference["ndcg_at_10"]) > 1e-12:
        raise ValueError("ALS model SHA-256 or validation NDCG differs from the selected ranker")
    booster = lgb.Booster(model_file=str(path))
    if (booster.feature_name() != [*feature_schema(), *ALS_FEATURES]
            or booster.current_iteration() != config["checkpoint"]["iteration"]):
        raise ValueError("The saved ALS ranker must use the frozen pool and the ALS feature schema")
    settings = config["als"]
    if any(split["settings"] != settings for split in prior["als_by_split"].values()):
        raise ValueError("Public ALS settings differ from training and validation")
    ranking = {"parameters": config["model"], "use_model": True, "depth": config["checkpoint"]["depth"],
               "blend_model_weight": 1.0}
    source, cutoff, _, request_hash, _ = original_split("submission")
    root, fit = fit_als(work, cutoff, settings)
    embeddings = Embeddings(root)
    output = work / "als_submission"
    output.mkdir(parents=True, exist_ok=True)
    answer = output / "answer.csv"
    manifest = output / "summary.json"
    con, _ = open_frozen_features(work, "submission")
    with con:
        if answer.is_file() and manifest.is_file():
            previous = json.loads(manifest.read_text(encoding="utf-8"))
            if (previous["sha256"] != reference["answer_sha256"] or previous["sha256"] != sha256(answer)
                    or previous["model_sha256"] != model_hash
                    or previous["public_request_ids_sha256"] != request_hash or previous["als_fit"]["path"] != fit["path"]):
                raise ValueError("Existing ALS submission differs from the current inputs")
            check_submission(con, answer)
            return previous
        requests = [r[0] for r in con.execute("SELECT request_id FROM public_requests ORDER BY request_id").fetchall()]
        context = request_context(source, cutoff, index, requests, blocked=False)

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

        if ranks != repeated or processed != con.execute("SELECT count(*) FROM candidate_pool").fetchone()[0]:
            raise ValueError("The public rankings are incomplete or not deterministic")
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output, delete=False) as file:
            partial = Path(file.name)
        try:
            with partial.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file, lineterminator="\n")
                writer.writerow(("request_id", "item_ids"))
                writer.writerows((request, " ".join(map(str, ranks.get(request, ())))) for request in requests)
            checked = check_submission(con, partial)
            if any(checked[key] != reference[expected] for key,expected in (
                    ("sha256", "answer_sha256"), ("file_bytes", "answer_bytes"), ("requests", "public_requests"))):
                raise ValueError(f"Replayed CSV differs from the release SHA-256 ({checked['sha256']})")
            if answer.is_file():
                if sha256(answer) != checked["sha256"]:
                    raise ValueError("The newly checked export differs from the existing answer.csv")
            else:
                partial.replace(answer)
        finally:
            partial.unlink(missing_ok=True)
        summary = {**checked, "path": answer.as_posix(), "model": path.as_posix(), "model_sha256": model_hash,
                   "public_request_ids_sha256": request_hash, "cutoff_us": cutoff, "als_fit": fit,
                   "scored_rows": processed, "deterministic": True, "prediction_seconds": prediction_seconds,
                   "wall_seconds": perf_counter() - started, "validation": prior["metrics"]}
        if "bootstrap" in prior:
            summary["bootstrap_vs_incumbent"] = prior["bootstrap"]
        save_json(manifest, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Export a separately checked ALS-feature answer.csv")
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/optimization"))
    parser.add_argument("--config", type=Path, default=Path("configs/final.toml"))
    args = parser.parse_args()
    result = export(args.work_dir, load_config(args.config))
    print(json.dumps({key: result[key] for key in ("path", "requests", "recommendations", "sha256", "wall_seconds")}))


if __name__ == "__main__":
    main()
