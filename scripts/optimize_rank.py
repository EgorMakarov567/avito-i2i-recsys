import argparse
from pathlib import Path

from src.optimization_ranking import catboost_experiments, frozen_inputs
from src.ranking_data import load_config
from src.retrieval_experiments import save_json
from src.retrieval_profile import profile
from src.temporal_audit import require_audit


def main():
    parser = argparse.ArgumentParser(description="Compare frozen LightGBM, CatBoost and rank ensembles")
    parser.add_argument("--work-dir",type=Path,default=Path("artifacts/optimization"))
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True,exist_ok=True)
    require_audit(args.work_dir)
    config = load_config(Path("configs/optimization.toml"))
    result,resource = profile(lambda:catboost_experiments(args.work_dir,config,frozen_inputs(args.work_dir)))
    save_json(args.work_dir/"model_comparison.json",{**result,"resources":resource})


if __name__=="__main__":
    main()
