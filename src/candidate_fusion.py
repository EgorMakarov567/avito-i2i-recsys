SOURCE_NAMES = ("history", "popularity", "covisit", "covisit_short", "view_view", "transition", "multi",
                "cf_binary", "cf_weighted", "cf_bm25", "cold")


def candidate_order(table: str, sources: list[str], method: str, settings: dict) -> str:
    if not sources or set(sources)-set(SOURCE_NAMES):
        raise ValueError("Unknown or empty candidate sources")
    limit = int(settings["candidate_limit"])
    k = int(settings["rrf_k"])
    protect = int(settings["protected_history"])
    names = ",".join(f"'{source}'" for source in sources)
    if method == "priority_multi":
        score = f"""-coalesce(min(rank) FILTER (WHERE source='history'),
            {limit}+min(rank) FILTER (WHERE source='multi'),
            {2*limit}+min(rank) FILTER (WHERE source NOT IN ('history','popularity','multi')),
            {3*limit}+min(rank) FILTER (WHERE source='popularity'))"""
        order = "score DESC,item_id"
    elif method == "priority":
        score = f"""-coalesce(min(rank) FILTER (WHERE source='history'),
            {limit}+min(rank) FILTER (WHERE source NOT IN ('history','popularity')),
            {2*limit}+min(rank) FILTER (WHERE source='popularity'))"""
        order = "score DESC,item_id"
    elif method in ("rrf", "weighted"):
        weight = "1.0"
        if method == "weighted":
            weight = "CASE source " + " ".join(
                f"WHEN '{source}' THEN {float(settings['weights'].get(source, settings['weights'].get('cf', 1)))}"
                for source in sources
            ) + " ELSE 1.0 END"
        score = f"sum(round(1000000000.0*({weight})/({k}+rank))::BIGINT)"
        order = "score DESC,item_id"
    elif method == "quota":
        quotas = "CASE source " + " ".join(
            f"WHEN '{source}' THEN {int(settings['quotas'].get(source,settings['quotas'].get('cf', 1)))}"
            for source in sources
        ) + " ELSE 1 END"
        quota = f"({quotas})"
        score = f"""-min(CASE WHEN rank<={quota} THEN (rank-1)::DOUBLE/{quota}
                    WHEN source='popularity' THEN 1+rank::DOUBLE/{limit}
                    ELSE 2+rank::DOUBLE/{limit} END)"""
        order = "score DESC,item_id"
    else:
        raise ValueError(f"Unknown fusion method {method}")
    if method in ("weighted", "quota"):
        order = f"CASE WHEN history_rank<={protect} THEN history_rank ELSE {protect+1} END,{order}"
    return f"""
        SELECT request_id,item_id,score,row_number() OVER (PARTITION BY request_id ORDER BY {order}) AS rank
        FROM (
            SELECT request_id,item_id,{score} AS score,min(rank) FILTER (WHERE source='history') AS history_rank
            FROM {table} WHERE source IN ({names}) GROUP BY request_id,item_id
        ) ranked
        QUALIFY rank<={limit}
        """
