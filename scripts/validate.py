import argparse
import json
from pathlib import Path
from time import perf_counter

from src.temporal import split_counts
from src.validation_run import read_config, split_db


def add_data_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.toml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/baseline"))
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare temporal and public slices")
    add_data_arguments(parser)
    parser.add_argument("--split", nargs="+", choices=("train_96h", "train_72h", "validation", "submission"),
                        default=("train_96h", "train_72h", "validation"))
    args = parser.parse_args()
    config = read_config(args.config)
    for split in args.split:
        started = perf_counter()
        with split_db(args.data_dir, args.work_dir, config, split, args.memory_limit, args.threads) as (con, cutoff, cached):
            counts = ({"requests": con.execute("SELECT count(*) FROM requests").fetchone()[0]}
                      if split == "submission" else split_counts(con))
            print(json.dumps({"split": split, "cutoff_us": cutoff, "cached": cached,
                              **counts, "seconds": perf_counter()-started}), flush=True)


if __name__ == "__main__":
    main()
