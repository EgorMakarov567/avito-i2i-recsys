import argparse
import json
from pathlib import Path
from time import perf_counter

import lightgbm as lgb

from scripts.rank_prepare import add_work_arguments, select_retrieval
from src.rank_learning import blend_positions, fit_blocks, groups_with_pairs, ordered_lists
from src.ranking_blocks import prepare_fit
from src.ranking_data import TRAIN_SPLITS
from src.ranking_experiments import rank_metrics, truth_for
from src.ranking_features import feature_schema
from src.retrieval_experiments import save_json
from src.retrieval_profile import profile


def main():
    parser = argparse.ArgumentParser(description="Compare a fixed-budget pointwise baseline on validation")
    add_work_arguments(parser)
    args = parser.parse_args()
    select_retrieval(args)
    manifest = json.loads((args.work_dir/"training_manifest.json").read_text(encoding="utf-8"))
    run = Path(manifest["run"])
    frozen = json.loads((run/"selection.json").read_text(encoding="utf-8"))
    paths = {split:prepare_fit(args.work_dir,split,args.memory_limit,args.threads)[0]
             for split in (*TRAIN_SPLITS,"validation")}
    loading = {"memory":args.memory_limit,"threads":args.threads,"spill":run/"spill_pointwise"}
    train = groups_with_pairs(fit_blocks([paths[split] for split in TRAIN_SPLITS],**loading))
    valid = fit_blocks([paths["validation"]],**loading)
    truth,total = truth_for("validation")
    pools = ordered_lists(valid,valid.heuristic,300)
    names = frozen["features"]
    columns = [list(feature_schema()).index(name) for name in names]
    parameters = dict(frozen["parameters"],n_estimators=frozen["best_iteration"])
    del parameters["lambdarank_truncation_level"]
    model = lgb.LGBMClassifier(objective="binary",verbosity=-1,**parameters)
    _, stats = profile(lambda:model.fit(train.x[:,columns],train.y,feature_name=names))
    started = perf_counter()
    scores = model.booster_.predict(valid.x[:,columns],num_threads=parameters["n_jobs"])
    ranks = blend_positions(scores,valid,1.0)
    elapsed = perf_counter()-started
    result = {
        "metrics":rank_metrics(truth,ordered_lists(valid,ranks),pools,total,300),
        "training_seconds":stats["seconds"],"peak_rss_bytes":stats["peak_rss_bytes"],
        "inference_seconds":elapsed,"best_iteration":model.booster_.current_iteration(),
        "train_rows":len(train.y),"train_groups":len(train.group),"train_positives":int(train.y.sum()),
        "features":names,"parameters":parameters,"checkpoint_rule":"fixed number of trees from selected LambdaRank",
    }
    save_json(run/"pointwise.json",result)
    print(json.dumps(result["metrics"]),flush=True)


if __name__ == "__main__":
    main()
