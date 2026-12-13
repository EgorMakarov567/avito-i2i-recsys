import numpy as np
import pytest

from src.rank_learning import RankingData, fit_ranker, groups_for, positions
from src.ranking_features import feature_schema
from src.ranking_metrics import evaluate_rankings, oracle_ndcg


def test_groups_are_contiguous_and_distinct_by_split():
    assert groups_for([("a","r"),("a","r"),("b","r")], np.array([0,1,1])).tolist() == [2,1]
    with pytest.raises(ValueError, match="contiguous"):
        groups_for([("a","r"),("a","s"),("a","r")], np.array([0,1,0]))
    with pytest.raises(ValueError, match="binary"):
        groups_for([("a","r")], np.array([2]))


def test_equal_scores_are_resolved_by_signed_item_id():
    scores = np.array([0.3,0.3,0.4,0.4])
    groups = np.array([0,0,1,1])
    items = np.array([5,-1,2,-2])
    actual = positions(scores, groups, items)
    np.testing.assert_array_equal(actual, [2,1,2,1])
    np.testing.assert_array_equal(actual, positions(scores, groups, items))


def test_oracle_uses_full_truth_and_counts_empty_and_missing_queries():
    truth = {"a": {1,2}, "b": {3}}
    pools = {"a": [8,2], "b": [9]}
    results = oracle_ndcg(truth, pools, 3, depth=2)
    assert results["positive"] == pytest.approx(0.3065735964)
    assert results["all"] == pytest.approx(0.2043823976)
    assert results["miss_positive_fraction"] == 0.5
    assert results["perfect_positive_fraction"] == 0
    rank_metrics = evaluate_rankings(truth, pools, 3)
    assert rank_metrics["positive"]["recall_at_10"] == 0.25
    assert rank_metrics["all"]["hit_rate_at_10"] == pytest.approx(1/3)


def test_lambdarank_runs_custom_metric_with_complete_truth():
    x = np.zeros((6,len(feature_schema())), dtype=np.float32)
    x[:,list(feature_schema()).index("fusion_rank")] = [1,2,3,1,2,3]
    data = RankingData(x,np.array([1,0,0,0,1,0]),np.array([3,3]),np.array(["a"]*3+["b"]*3),
                       np.arange(6),np.array([1,2,3,1,2,3]))
    model, stats = fit_ranker(data,data,{"a":{0,6},"b":{4}},["fusion_rank"],
                              {"n_estimators":6,"min_child_samples":1,"n_jobs":2},2,2)
    assert 1 <= stats["best_iteration"] <= 6
    assert all(0 <= value < 1 for _,value in stats["checkpoints"])
    assert model.booster_.feature_name() == ["fusion_rank"]
