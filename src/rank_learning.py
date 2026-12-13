from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import duckdb
import lightgbm as lgb
import numpy as np

from src.metrics import DISCOUNTS, IDEAL_DCG
from src.ranking_features import feature_schema


def groups_for(keys, labels: np.ndarray) -> np.ndarray:
    if len(keys) != len(labels) or not np.isin(labels,(0,1)).all():
        raise ValueError("Expected one binary label per ranking row")
    seen = set()
    sizes = []
    previous = None
    for key in keys:
        if key != previous:
            if key in seen:
                raise ValueError("Ranking groups must be contiguous")
            seen.add(key)
            sizes.append(0)
            previous = key
        sizes[-1] += 1
    return np.asarray(sizes, dtype=np.int32)


def positions(scores: np.ndarray, group_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
    if not len(scores):
        return np.empty(0, dtype=np.int32)
    order = np.lexsort((item_ids,-scores,group_ids))
    sorted_groups = group_ids[order]
    sequence = np.arange(len(order), dtype=np.int32)
    starts = np.maximum.accumulate(np.where(np.r_[True, sorted_groups[1:]!=sorted_groups[:-1]],sequence,0))
    ranks = np.empty_like(sequence)
    ranks[order] = sequence-starts+1
    return ranks


@dataclass
class RankingData:
    x: np.ndarray
    y: np.ndarray
    group: np.ndarray
    requests: np.ndarray
    items: np.ndarray
    heuristic: np.ndarray

    @property
    def group_ids(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.group), dtype=np.int32),self.group)


def fit_blocks(paths: list[Path], depth: int = 300, expected_splits: tuple[str,...] | None = None,
               memory: str = "4GB", threads: int = 4, spill: Path | None = None) -> RankingData:
    names = list(feature_schema())
    with duckdb.connect() as con:
        con.execute("SET threads=?", [threads])
        con.execute("SET memory_limit=?", [memory])
        con.execute("SET max_temp_directory_size='32GB'")
        if spill is not None:
            con.execute("SET temp_directory=?", [str(spill)])
        query = f"""
            SELECT split,request_id,candidate_item_id,label,{','.join(f'cast({n} AS FLOAT) AS {n}' for n in names)}
            FROM read_parquet(?) WHERE fusion_rank<=?
            ORDER BY split,request_id,fusion_rank
            """
        params = [[str(p) for p in paths], depth]
        relation = con.sql(query, params=params)
        if relation.columns != ["split","request_id","candidate_item_id","label",*names]:
            raise ValueError("Unexpected ranking feature schema")
        blocks = relation.to_arrow_reader(batch_size=65536)
        matrix, labels, items, requests, splits = [], [], [], [], []
        for batch in blocks:
            matrix.append(np.column_stack([batch.column(i+4).to_numpy(zero_copy_only=False)
                                          for i in range(len(names))]))
            labels.append(batch.column(3).to_numpy(zero_copy_only=False))
            items.append(batch.column(2).to_numpy(zero_copy_only=False))
            splits.extend(batch.column(0).to_pylist())
            requests.extend(batch.column(1).to_pylist())
    if expected_splits is not None and set(splits)!=set(expected_splits):
        raise ValueError(f"Training block split provenance differs from {expected_splits}")
    x = np.concatenate(matrix, dtype=np.float32)
    y = np.concatenate(labels)
    group = groups_for(list(zip(splits, requests)), y)
    if int(group.sum()) != x.shape[0] or x.shape[0] != len(y):
        raise ValueError("Ranking group sizes do not sum to the row count")
    return RankingData(x,y,group,np.asarray(requests),np.concatenate(items),
                       x[:,names.index("fusion_rank")].astype(np.int32))


def groups_with_pairs(data: RankingData) -> RankingData:
    start = np.r_[0,np.cumsum(data.group[:-1])]
    positives = np.add.reduceat(data.y,start)
    keep = (positives>0)&(positives<data.group)
    rows = np.repeat(keep,data.group)
    return RankingData(data.x[rows],data.y[rows],data.group[keep],data.requests[rows],
                       data.items[rows],data.heuristic[rows])


def names_for(groups) -> list[str]:
    return [name for name, spec in feature_schema().items() if spec["group"] in groups]


def fit_ranker(train: RankingData, validation: RankingData, truth: dict, names: list[str],
               params: dict, every: int, patience: int, feature_order: list[str] | None = None):
    features = feature_order if feature_order is not None else list(feature_schema())
    columns = [features.index(name) for name in names]
    group_ids = validation.group_ids
    request_group = validation.requests[np.r_[0,np.cumsum(validation.group[:-1])]]
    idcg = np.asarray([IDEAL_DCG[min(len(truth[r]),10)] for r in request_group], dtype=np.float64)
    positive_rows = np.flatnonzero(validation.y)
    discounts = np.asarray(DISCOUNTS)
    checkpoints = []
    iteration = 0
    best = (0, -1.0, [])

    def custom_ndcg(y_true, prediction, weight, group):
        nonlocal iteration
        iteration += 1
        if iteration==1 or iteration%every==0:
            ranks = positions(prediction,group_ids,validation.items)
            hits = positive_rows[ranks[positive_rows]<=10]
            score = np.sum(discounts[ranks[hits]-1] / idcg[group_ids[hits]]) / len(truth)
            checkpoints.append((iteration,float(score)))
        return "task_ndcg",checkpoints[-1][1],True

    def stop(env):
        nonlocal best
        step,value = checkpoints[-1]
        if value>best[1]+1e-12:
            best = (step,value,list(env.evaluation_result_list))
        if step-best[0]>=every*patience or env.iteration==env.end_iteration-1:
            raise lgb.callback.EarlyStopException(best[0]-1,best[2])

    model = lgb.LGBMRanker(objective="lambdarank", metric="None", verbosity=-1,
                          importance_type="gain", **params)
    started = perf_counter()
    model.fit(train.x[:,columns],train.y,group=train.group,feature_name=names,
              eval_X=validation.x[:,columns],eval_y=validation.y,eval_group=[validation.group],
              eval_at=[10],eval_metric=custom_ndcg,callbacks=[stop])
    return model, {"training_seconds":perf_counter()-started,"best_iteration":best[0],
                   "checkpoints":checkpoints,"features":names,"train_rows":len(train.y),
                   "train_groups":len(train.group),"train_positives":int(train.y.sum())}


def ordered_lists(data: RankingData, ranks: np.ndarray, limit=10) -> dict:
    mask = ranks<=limit
    items, selected, priority = data.items[mask],data.requests[mask],ranks[mask]
    order = np.lexsort((priority,selected))
    out = {}
    for row in order:
        out.setdefault(str(selected[row]),[]).append(int(items[row]))
    return out


def blend_positions(scores: np.ndarray, data: RankingData, alpha: float) -> np.ndarray:
    group_ids = data.group_ids
    model_rank = positions(scores,group_ids,data.items)
    if alpha == 1:
        return model_rank
    return positions(-(alpha*model_rank+(1-alpha)*data.heuristic),group_ids,data.items)
