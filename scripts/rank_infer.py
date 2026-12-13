import argparse
import json

from scripts.rank_prepare import add_work_arguments, select_retrieval
from src.ranked_inference import infer


def main():
    parser = argparse.ArgumentParser(description="Evaluate the frozen ranker and create a checked answer.csv")
    add_work_arguments(parser)
    parser.add_argument("--split",nargs="+",choices=("validation","local_test","submission"),
                        default=("validation","local_test","submission"))
    args = parser.parse_args()
    select_retrieval(args)
    for split in args.split:
        result = infer(args.work_dir,split,args.memory_limit,args.threads)
        print(json.dumps({key:value for key,value in result.items() if key!="segments"}),flush=True)


if __name__ == "__main__":
    main()
