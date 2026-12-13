import argparse
import json
from pathlib import Path

from src.als_retrieval import fit_als
from src.optimization_als import evaluate_vectors
from src.ranking_data import load_config, original_split
from src.retrieval_experiments import save_json


def main():
    parser = argparse.ArgumentParser(description="Measure bounded ALS fit and grouped exact retrieval")
    parser.add_argument("--work-dir",type=Path,default=Path("artifacts/optimization"))
    parser.add_argument("--pilot-only",action="store_true")
    parser.add_argument("--numpy-only",action="store_true")
    args = parser.parse_args()
    cfg = load_config(Path("configs/optimization.toml"))
    if args.pilot_only:
        settings = {name: value for name,value in cfg["als"].items() if name != "history_hours"}
        _,stats = fit_als(args.work_dir,original_split("validation")[1],settings,pilot=True)
        save_json(args.work_dir/"als_pilot.json",stats)
    else:
        expected = cfg["als"]
        cutoff = original_split("validation")[1]
        pilots = [json.loads(p.read_text(encoding="utf-8")) for p in
                  (args.work_dir/"als_recent_pilot.json",args.work_dir/"als_pilot.json") if p.is_file()]
        if not any(p["pilot"] and p["cutoff_us"]==cutoff and p["iterations_seconds"]
                   and p["settings"].get("history_hours",float("inf"))>=expected.get("history_hours",float("inf"))
                   and all(p["settings"].get(k)==v for k,v in expected.items() if k not in ("history_hours","top_k"))
                   for p in pilots):
            raise ValueError("Measure a matching ALS pilot at this cutoff and at least this history length")
        evaluate_vectors(args.work_dir,cfg,not args.numpy_only)


if __name__=="__main__":
    main()
