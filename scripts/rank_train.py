import argparse
from pathlib import Path

from scripts.rank_prepare import add_work_arguments, select_retrieval
from src.ranking_experiments import train_experiments


def main():
    parser = argparse.ArgumentParser(description="Train and select LambdaRank on existing time slices")
    add_work_arguments(parser)
    parser.add_argument("--config", type=Path, default=Path("configs/ranking.toml"))
    args = parser.parse_args()
    select_retrieval(args)
    result = train_experiments(args.work_dir,args.config,args.memory_limit,args.threads)
    print(f"Frozen ranker: {result['selected']['winner']} at depth {result['selected']['depth']}",flush=True)


if __name__ == "__main__":
    main()
