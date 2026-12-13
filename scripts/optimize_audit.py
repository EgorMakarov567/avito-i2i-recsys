import argparse
from pathlib import Path

from src.retrieval_experiments import save_json
from src.retrieval_profile import profile
from src.temporal_audit import audit, validate_audit


def main():
    parser = argparse.ArgumentParser(description="Recompute temporal labels from public Parquet")
    parser.add_argument("--work-dir",type=Path,default=Path("artifacts/optimization"))
    parser.add_argument("--sample",type=int,default=2500)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True,exist_ok=True)
    result,resource = profile(lambda:audit(args.work_dir,args.sample))
    try:
        validate_audit(result)
    except ValueError:
        save_json(args.work_dir/"audit_failed.json",{**result,"resources":resource,"status":"failed"})
        raise
    save_json(args.work_dir/"audit.json",{**result,"resources":resource,"status":"passed"})


if __name__=="__main__":
    main()
