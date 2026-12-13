import argparse
import json
import os
from pathlib import Path

from src.ranking_blocks import prepare_fit
from src.ranking_data import open_ranking_slice
from src.ranking_features import build_feature_stats
from src.retrieval_experiments import save_json
from src.retrieval_profile import profile


def add_work_arguments(parser):
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/ranking"))
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--retrieval-manifest",type=Path,default=Path("artifacts/retrieval/summary.json"))


def select_retrieval(args):
    os.environ["AVITO_RANK_RETRIEVAL_MANIFEST"] = str(args.retrieval_manifest)


def main():
    parser = argparse.ArgumentParser(description="Prepare point-in-time ranking features")
    add_work_arguments(parser)
    parser.add_argument("--split", choices=("train_96h","train_72h","validation","submission"), nargs="+",
                        default=("train_96h","train_72h","validation"))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    select_retrieval(args)
    for split in args.split:
        if split == "submission":
            if args.pilot:
                parser.error("--pilot is for supervised slices")
            con, directory, cutoff, resources = open_ranking_slice(args.work_dir,split,args.memory_limit,args.threads)
            with con:
                _, resources["aggregates"] = profile(lambda: build_feature_stats(con,cutoff,reuse=True))
            first = directory/"prepare_resources.json"
            if not first.exists():
                save_json(first,resources)
            print(json.dumps({"split":split,"cutoff_us":cutoff,"resources":resources}),flush=True)
            continue
        path, report = prepare_fit(args.work_dir, split, args.memory_limit, args.threads, args.pilot)
        print(json.dumps({**report, "path":str(path)}), flush=True)


if __name__ == "__main__":
    main()
