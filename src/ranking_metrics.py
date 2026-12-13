from src.metrics import DISCOUNTS, IDEAL_DCG


def oracle_ndcg(truth: dict, pools: dict, total_requests: int, depth: int) -> dict:
    gains = []
    for request, relevant in truth.items():
        if relevant:
            found = len(relevant.intersection(pools.get(request, ())[:depth]))
            gains.append(IDEAL_DCG[min(found,10)]/IDEAL_DCG[min(len(relevant),10)])
    positive = len(gains)
    return {
        "all":sum(gains)/total_requests if total_requests else None,
        "positive":sum(gains)/positive if positive else None,
        "miss_positive_fraction":gains.count(0)/positive if positive else None,
        "perfect_positive_fraction":gains.count(1)/positive if positive else None,
        "perfect_all_fraction":gains.count(1)/total_requests if total_requests else None,
    }


def evaluate_rankings(truth: dict, rankings: dict, total_requests: int) -> dict:
    recall = hits = ndcg = positive = 0
    for request, relevant in truth.items():
        if not relevant:
            continue
        positive += 1
        ranked = rankings.get(request, ())[:10]
        found = [position for position,item in enumerate(ranked) if item in relevant]
        recall += len(found)/len(relevant)
        hits += bool(found)
        ndcg += sum(DISCOUNTS[position] for position in found)/IDEAL_DCG[min(len(relevant),10)]

    def averages(n):
        return {key:value/n if n else None for key,value in
                (("ndcg_at_10",ndcg),("hit_rate_at_10",hits),("recall_at_10",recall))}

    return {"all":averages(total_requests),"positive":averages(positive),
            "requests":total_requests,"positive_requests":positive}


def candidate_recall(truth: dict, pools: dict, depth: int) -> float:
    recall = [len(items.intersection(pools.get(request,())[:depth]))/len(items)
              for request,items in truth.items() if items]
    return sum(recall)/len(recall) if recall else 0.0
