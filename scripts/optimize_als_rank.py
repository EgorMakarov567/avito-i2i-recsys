import argparse
import json
from pathlib import Path

from src.als_rank_features import fit_als_rankers
from src.ranking_data import load_config


def main():
    parser = argparse.ArgumentParser(description="Test ALS ranking features with independent cutoff factors")
    parser.add_argument("--work-dir",type=Path,default=Path("artifacts/optimization"))
    args = parser.parse_args()
    result = json.loads((args.work_dir/"als_validation.json").read_text(encoding="utf-8"))
    if "exact_benchmark" not in result:
        raise ValueError("ALS validation and vector benchmark must finish before ranking experiments")
    baseline = result["sources"]["existing"]["candidate_recall_at_300"]
    gain = result["sources"]["combined"]["candidate_recall_at_300"]-baseline
    diagnostic = max(row["bootstrap"]["delta"] for row in result["fixed_pool_signal_diagnostic"].values())
    if gain<.003 and diagnostic<.001:
        print(f"ALS gate closed: Candidate Recall delta {gain:.6f}, fixed-pool diagnostic NDCG delta {diagnostic:.6f}")
        return
    fit_als_rankers(args.work_dir,load_config(Path("configs/optimization.toml")),use_expansion=gain>=.003)


if __name__=="__main__":
    main()
