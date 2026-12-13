from src.metrics import DISCOUNTS, IDEAL_DCG


K_VALUES = (50, 100, 200, 300)
SEGMENTS = ("viewed", "new_other", "cold", "rare", "small_group", "large_group")


def target_labels(con, settings):
    small = int(settings["small_group_max"])
    large = int(settings["large_group_min"])
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE target_labels AS
        WITH target_users AS (
            SELECT t.*,r.user_id FROM targets t JOIN requests r USING(request_id)
        ), prior AS (
            SELECT e.user_id,e.item_id,bool_or(event_type='view') AS viewed
            FROM user_events e SEMI JOIN target_users t USING(user_id,item_id) GROUP BY ALL
        )
        SELECT l.request_id,l.item_id,coalesce(u.viewed,false) AS viewed,
            (u.item_id IS NULL AND p.events IS NOT NULL) AS new_other,
            p.events IS NULL AS cold,coalesce(p.events BETWEEN 1 AND 5,false) AS rare,
            coalesce(g.eligible_items<={small},false) AS small_group,
            coalesce(g.eligible_items>={large},false) AS large_group
        FROM target_users l LEFT JOIN prior u USING(user_id,item_id)
        LEFT JOIN full_item_activity p USING(item_id)
        LEFT JOIN eligible_group_sizes g USING(request_id)
        """)


def score_matches(rows, total_requests: int, covered_requests: int) -> dict:
    recall = {k: 0.0 for k in K_VALUES}
    ndcg = hits = positive = 0
    segments = {segment: {"requests": 0, "target_pairs": 0, "recall_sum": {k: 0.0 for k in K_VALUES}}
                for segment in SEGMENTS}
    for (matches,) in rows:
        positive += 1
        ranks = [match["rank"] for match in matches if match["rank"] is not None]
        for k in K_VALUES:
            recall[k] += sum(rank<=k for rank in ranks) / len(matches)
        dcg = sum(DISCOUNTS[rank-1] for rank in ranks if rank<=10)
        ndcg += dcg / IDEAL_DCG[min(len(matches),10)]
        hits += dcg > 0
        for segment, result in segments.items():
            subset = [match["rank"] for match in matches if match[segment]]
            if subset:
                result["requests"] += 1
                result["target_pairs"] += len(subset)
                for k in K_VALUES:
                    result["recall_sum"][k] += sum(rank is not None and rank<=k for rank in subset)/len(subset)
    if not positive or not total_requests:
        raise ValueError("Validation must include at least one request with eligible targets")

    def averages(count):
        return {**{f"recall_at_{k}": value/count for k, value in recall.items()},
                "ndcg_at_10": ndcg/count,"hit_rate_at_10": hits/count}

    for result in segments.values():
        count = result["requests"]
        result.update({f"recall_at_{k}": value/count if count else None
                       for k, value in result.pop("recall_sum").items()})
    return {"requests": total_requests, "positive_requests": positive,
            "candidate_coverage": covered_requests/total_requests, "all": averages(total_requests),
            "positive": averages(positive), "segments": segments}
