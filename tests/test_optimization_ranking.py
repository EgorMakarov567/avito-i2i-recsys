import pytest

from src.optimization_ranking import paired_users


def test_paired_bootstrap_resamples_users_and_preserves_query_weights():
    truth = {"a": {1}, "b": {2}, "c": {3}, "empty": set()}
    reference = {"c": [3]}
    experiment = {"a": [1], "b": [2]}
    users = {"a": 100, "b": 100, "c": 200, "empty": 300}

    result = paired_users(reference, experiment, truth, users, draws=1000)

    assert result["delta"] == pytest.approx(1 / 3)
    assert result["users"] == 2
    assert result["ci95"] == [-1, 1]
    assert result == paired_users(reference, experiment, truth, users, draws=1000)
