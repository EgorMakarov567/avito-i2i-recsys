import hashlib
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import pyarrow as pa

from src.als_retrieval import fit_als, merge_sources
from src.als_signals import ALS_FEATURES, ALS_SOURCES, Embeddings, request_context, retrieve, score_pairs
from src.optimization_ranking import RANKING_WORK, frozen_path, frozen_training, paired_users, user_ids
from src.rank_learning import RankingData, fit_blocks, fit_ranker, groups_with_pairs, ordered_lists, positions
from src.ranking_blocks import load_pool_block
from src.ranking_data import TRAIN_SPLITS, load_config, original_split, ranking_directory, retrieval_protocol
from src.ranking_experiments import rank_metrics, truth_for
from src.ranking_features import feature_query, feature_schema
from src.retrieval_experiments import save_json
from src.retrieval_profile import profile


SOURCE_FEATURES = tuple(f"als_{mode}_{field}" for mode in ALS_SOURCES for field in ("rank","present"))


def extra_columns(embeddings, context, data, source_lists=None):
    base = score_pairs(embeddings,context,data.requests,data.items)
    if source_lists is None:
        return base
    extra = np.full((len(data.y),len(SOURCE_FEATURES)),np.nan,dtype=np.float32)
    for mode,s in enumerate(ALS_SOURCES):
        extra[:,mode*2+1] = 0
        by_request = {req:{item:j+1 for j,item in enumerate(items)}
                      for req,items in source_lists[s].items()}
        for i,(req,item) in enumerate(zip(data.requests,data.items)):
            rank = by_request.get(req,{}).get(item)
            if rank is not None:
                extra[i,mode*2:mode*2+2] = rank,1
    return np.column_stack((base,extra))


def open_frozen_features(work, role):
    source,cutoff,*_ = original_split(role)
    stats_db = ranking_directory(RANKING_WORK,role)[0]/"rank.duckdb"
    con = duckdb.connect()
    try:
        con.execute("SET threads=4; SET memory_limit='4GB'; SET max_temp_directory_size='32GB'")
        con.execute("SET temp_directory=?",[str(work/"spill_als_rank")])
        for alias,path in (("timeline",source),("frozen",stats_db)):
            escaped = path.resolve().as_posix().replace("'","''")
            con.execute(f"ATTACH '{escaped}' AS {alias} (READ_ONLY)")
        version = hashlib.sha256(Path(feature_query.__code__.co_filename).read_bytes() + str(cutoff).encode()).hexdigest()
        if not con.execute("SELECT 1 FROM frozen.main.feature_stats_version WHERE version=?", [version]).fetchall():
            raise ValueError(f"Stale ranking features for {role}. Run scripts.rank_prepare --split {role}")
        for name in ("requests","catalog","user_events","blocked"):
            con.execute(f"CREATE TEMP VIEW {name} AS SELECT * FROM timeline.main.{name}")
        if role=="submission":
            con.execute("CREATE TEMP VIEW public_requests AS SELECT * FROM timeline.main.public_requests")
        else:
            con.execute("CREATE TEMP VIEW targets AS SELECT * FROM timeline.main.targets")
        for name in ("item_stats","buyer_stats","ui_stats","buyer_locations","buyer_groups","request_context"):
            con.execute(f"CREATE TEMP VIEW {name} AS SELECT * FROM frozen.main.{name}")
        if role=="validation":
            _,files,_ = retrieval_protocol()
            quoted = (files[0].parent.resolve().as_posix()+"/*.parquet").replace("'","''")
            con.execute(f"CREATE TEMP VIEW candidate_pool AS SELECT * FROM read_parquet('{quoted}',filename=true)")
        else:
            con.execute("""
                CREATE TEMP VIEW sources AS SELECT * FROM frozen.main.sources;
                CREATE TEMP VIEW candidate_pool AS
                SELECT request_id,item_id AS candidate_item_id,rank,score AS fusion_score FROM frozen.main.rank_pool;
                """)
        con.fetchall()
        return con,cutoff
    except BaseException:
        con.close()
        raise


def materialize_expanded(work, role, requests, source_lists, reference_pools):
    joined = []
    for req in requests:
        ordered = merge_sources(reference_pools.get(req,()),[source_lists[s].get(req,()) for s in ALS_SOURCES],20,300)
        joined.extend((req,item,n+1) for n,item in enumerate(ordered))
    frozen = frozen_path(role)
    digest = hashlib.sha256(f"{frozen}:{frozen.stat().st_mtime_ns}:{frozen.stat().st_size}".encode())
    digest.update(Path(__file__).read_bytes())
    for req,item,rank in joined:
        digest.update(f"{req}:{item}:{rank}\n".encode())
    output = work/f"als_expanded_{role}_{digest.hexdigest()[:16]}.parquet"
    if output.is_file():
        return output
    con,cutoff = open_frozen_features(work,role)
    with con:
        con.register("allowed_requests",pa.table({"request_id":requests}))
        reqs,items,ranks = zip(*joined)
        con.register("updated_keys",pa.table({"request_id":reqs,"candidate_item_id":pa.array(items,type=pa.int32()),
                                             "rank":pa.array(ranks,type=pa.int32())}))
        con.execute("CREATE TEMP TABLE selected_requests AS SELECT * FROM allowed_requests")
        load_pool_block(con,role,selected=True)
        con.execute("""
            ALTER TABLE feature_pool RENAME TO original_feature_pool;
            CREATE TEMP TABLE feature_pool AS SELECT k.*,p.fusion_score,p.source_features
            FROM updated_keys k LEFT JOIN original_feature_pool p USING(request_id,candidate_item_id);
            """)
        temp = output.with_suffix(".tmp")
        con.execute(f"""
            COPY (SELECT '{role}' AS split,f.*,(t.item_id IS NOT NULL)::UTINYINT AS label
                FROM ({feature_query(cutoff)}) f LEFT JOIN targets t
                 ON f.request_id=t.request_id AND f.candidate_item_id=t.item_id
                ORDER BY f.request_id,f.fusion_rank) TO ? (FORMAT PARQUET,COMPRESSION ZSTD)
            """,[str(temp)])
        temp.replace(output)
    return output


def join_blocks(blocks):
    fields = ("x","y","group","requests","items","heuristic")
    return RankingData(*(np.concatenate([getattr(b,name) for b in blocks]) for name in fields))


def fit_als_rankers(work, cfg, use_expansion):
    prepared = {}
    settings = load_config(Path("configs/retrieval.toml"))["index"]
    for role in (*TRAIN_SPLITS,"validation"):
        source,cutoff,*_ = original_split(role)
        root,fit = fit_als(work,cutoff,cfg["als"])
        # The input parquet is the frozen fit cohort. Global ALS factors are independent of this cohort.
        original = fit_blocks([frozen_path(role)],spill=work/"fit_spill")
        requests = sorted(set(original.requests))
        embeddings = Embeddings(root)
        ctx = request_context(source,cutoff,settings,requests,blocked=use_expansion)
        x = extra_columns(embeddings,ctx,original)
        original.x = np.column_stack((original.x,x))
        expanded = None
        if use_expansion:
            reference = ordered_lists(original,original.heuristic,300)
            source_lists,_,_,_ = retrieve(embeddings,ctx,cfg["als"]["top_k"],benchmark=False)
            data = materialize_expanded(work,role,requests,source_lists,reference)
            expanded = fit_blocks([data],spill=work/"fit_spill")
            expanded.x = np.column_stack((expanded.x,extra_columns(embeddings,ctx,expanded,source_lists)))
        prepared[role] = (original,expanded,fit)
        print(f"ALS ranking features for {role}: {len(original.y):,} frozen rows",flush=True)

    frozen = frozen_training()["selected"]
    truth,total = truth_for("validation")
    val = prepared["validation"][0]
    pools = ordered_lists(val,val.heuristic,300)
    import lightgbm as lgb

    ref = lgb.Booster(model_file=frozen["model"])
    cols = [list(feature_schema()).index(name) for name in frozen["features"]]
    ref_ranks = positions(ref.predict(val.x[:,cols],num_threads=8),val.group_ids,val.items)
    reference = ordered_lists(val,ref_ranks)
    result = {}
    for index,name in ((0,"features_only"),(1,"retrieval_and_features")):
        if index and not use_expansion:
            continue
        train = groups_with_pairs(join_blocks([prepared[role][index] for role in TRAIN_SPLITS]))
        valid = prepared["validation"][index]
        ordered_features = [*feature_schema(),*ALS_FEATURES,*(SOURCE_FEATURES if index else ())]
        (model,stats),resources = profile(lambda:fit_ranker(train,valid,truth,ordered_features,
            frozen["parameters"],25,4,feature_order=ordered_features))
        start = perf_counter()
        prediction = model.booster_.predict(valid.x,num_iteration=stats["best_iteration"],num_threads=8)
        ranked = ordered_lists(valid,positions(prediction,valid.group_ids,valid.items))
        inference_seconds = perf_counter()-start
        path = work/f"als_{name}.txt"
        model.booster_.save_model(str(path),num_iteration=stats["best_iteration"])
        result[name] = {"metrics":rank_metrics(truth,ranked,ordered_lists(valid,valid.heuristic,300),total,300),
            "model":str(path),"training":stats,"resources":resources,"inference_seconds":inference_seconds,
            "bootstrap":paired_users(reference,ranked,truth,user_ids(),2000),
            "als_by_split":{role:value[2] for role,value in prepared.items()}}
        save_json(work/"als_rank_comparison.json",result)
        print(f"{name}: {result[name]['metrics']['positive']['ndcg_at_10']:.6f}",flush=True)
    return result
