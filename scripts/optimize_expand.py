import argparse
from pathlib import Path

from src.extended_training import evaluate_expansion, expanded_fit
from src.ranking_data import load_config
from src.temporal_audit import require_audit


def main():
    parser = argparse.ArgumentParser(description="Extend train with one earlier disjoint cutoff")
    parser.add_argument("--work-dir",type=Path,default=Path("artifacts/optimization"))
    args = parser.parse_args()
    require_audit(args.work_dir)
    config = load_config(Path("configs/optimization.toml"))
    evaluate_expansion(args.work_dir,*expanded_fit(args.work_dir,config))


if __name__=="__main__":
    main()
