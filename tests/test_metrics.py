import pytest

from src.metrics import evaluate


def test_metrics_use_all_truth_and_both_denominators():
    rows = [
        ([1, 2, 1, 3], [2, 4]),
        ([10], []),
        ([], [20]),
    ]
    result = evaluate(rows)
    assert result["requests"] == 3
    assert result["positive_requests"] == 2
    assert result["candidate_coverage"] == pytest.approx(2 / 3)
    assert result["mean_list_length_at_10"] == pytest.approx(4 / 3)
    assert result["all"]["recall_at_100"] == pytest.approx(1 / 6)
    assert result["positive"]["recall_at_100"] == pytest.approx(0.25)
    assert result["all"]["hit_rate_at_10"] == pytest.approx(1 / 3)
    assert result["all"]["ndcg_at_10"] == pytest.approx(0.1289509357)


def test_rank_limits_and_no_positive_requests():
    result = evaluate([(range(101), [10, 99, 100])])
    assert result["all"]["recall_at_100"] == pytest.approx(2 / 3)
    assert result["all"]["hit_rate_at_10"] == 0
    assert result["all"]["ndcg_at_10"] == 0
    assert evaluate([([], [])])["positive"]["recall_at_100"] is None
