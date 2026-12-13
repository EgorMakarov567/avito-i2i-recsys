from collections.abc import Iterable
from math import log2


DISCOUNTS = tuple(1 / log2(rank + 2) for rank in range(10))
IDEAL_DCG = tuple(sum(DISCOUNTS[:n]) for n in range(11))
METRICS = ("recall_at_100", "ndcg_at_10", "hit_rate_at_10")


def evaluate(rows: Iterable[tuple[Iterable[int], Iterable[int]]]) -> dict:
    totals = [0.0, 0.0, 0.0]
    queries = positive = covered = length = 0
    for ranking, relevant in rows:
        top = list(dict.fromkeys(ranking))[:100]
        truth = set(relevant)
        queries += 1
        covered += bool(top)
        length += min(10, len(top))
        if truth:
            positive += 1
            totals[0] += len(truth.intersection(top)) / len(truth)
            dcg = sum(discount for item, discount in zip(top, DISCOUNTS) if item in truth)
            totals[1] += dcg / IDEAL_DCG[min(len(truth), 10)]
            totals[2] += dcg > 0
    return {
        "requests": queries, "positive_requests": positive,
        "candidate_coverage": covered / queries if queries else None,
        "mean_list_length_at_10": length / queries if queries else None,
        "all": {name: value / queries if queries else None for name, value in zip(METRICS, totals)},
        "positive": {name: value / positive if positive else None for name, value in zip(METRICS, totals)},
    }
