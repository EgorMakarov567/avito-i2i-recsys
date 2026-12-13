import hashlib
import json
from itertools import zip_longest
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import psutil
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from src.retrieval_experiments import save_json
from src.retrieval_profile import profile


def csr_interactions(con, cutoff: int, weights: list[int], alpha: float, modulo: int = 1,
                     first_time: int = -(2**63)):
    con.execute("""
        CREATE OR REPLACE TEMP TABLE weighted_pairs AS
        SELECT user_id,item_id,(1+?*ln(1+sum(
              CASE event_type WHEN 'view' THEN ? WHEN 'favorite' THEN ? ELSE ? END)))::FLOAT confidence
        FROM (
            SELECT DISTINCT user_id,item_id,event_type,event_time_offset_us
            FROM history WHERE event_time_offset_us<? AND event_time_offset_us>=?
                AND event_type IN ('view','favorite','first_text_message')
                AND hash(user_id)%?=0
        ) h GROUP BY user_id,item_id
        """,[alpha,*weights,cutoff,first_time,modulo])
    items = con.execute("SELECT DISTINCT item_id FROM weighted_pairs ORDER BY item_id").fetchnumpy()["item_id"]
    stats = con.execute("SELECT user_id,count(*) AS n FROM weighted_pairs GROUP BY user_id ORDER BY user_id").fetchnumpy()
    users = stats["user_id"]
    row_ptr = np.r_[0,np.cumsum(stats["n"],dtype=np.int64)]
    if not len(users) or row_ptr[-1]>=2**31:
        raise ValueError("Implicit training requires a nonempty CSR with 32-bit indices")
    values = np.empty(int(row_ptr[-1]),dtype=np.float32)
    indices = np.empty_like(values,dtype=np.int32)
    offset = 0
    with con.sql("SELECT item_id,confidence FROM weighted_pairs ORDER BY user_id,item_id").to_arrow_reader(
            batch_size=524288) as reader:
        for batch in reader:
            end = offset+batch.num_rows
            values[offset:end] = batch.column(1).to_numpy(zero_copy_only=False)
            indices[offset:end] = np.searchsorted(items,batch.column(0).to_numpy(zero_copy_only=False))
            offset = end
    if offset!=len(values):
        raise ValueError("CSR pair count changed while reading")
    return csr_matrix((values,indices,row_ptr.astype(np.int32)),shape=(len(users),len(items))),users,items


def normalize(matrix):
    norm = np.linalg.norm(matrix,axis=1,keepdims=True)
    return np.divide(matrix,norm,out=np.zeros_like(matrix),where=norm>0)


def top_indices(ids: np.ndarray, scores: np.ndarray, k: int) -> np.ndarray:
    valid = np.flatnonzero(np.isfinite(scores))
    if len(valid)>k:
        current = scores[valid]
        boundary = np.partition(current,len(valid)-k)[len(valid)-k]
        high = valid[current>boundary]
        tied = valid[current==boundary]
        tied = tied[np.argsort(ids[tied],kind="stable")[:k-len(high)]]
        valid = np.r_[high,tied]
    return valid[np.lexsort((ids[valid],-scores[valid]))]


def exact_group(queries, items, factors, blocked, k: int, block: int = 32768):
    result = [[] for _ in queries]
    values = [[] for _ in queries]
    for start in range(0,len(items),block):
        ids = items[start:start+block]
        scores = queries@factors[start:start+block].T
        for row,exclude in enumerate(blocked):
            scores[row,np.isin(ids,exclude)] = -np.inf
            best = top_indices(ids,scores[row],k)
            combined = np.r_[np.asarray(result[row],dtype=ids.dtype),ids[best]]
            ranks = np.r_[np.asarray(values[row],dtype=np.float32),scores[row,best]]
            chosen = top_indices(combined,ranks,k)
            result[row] = combined[chosen].tolist()
            values[row] = ranks[chosen].tolist()
    return result,values


def merge_sources(base, added, protect: int, depth: int) -> list:
    # Stable round-robin after the untouched prefix, without comparing incompatible raw scores.
    prefix = list(base[:protect])
    seen = set(prefix)
    out = list(prefix)
    queues = [*added,base[protect:]]
    for column in zip_longest(*queues):
        for item in column:
            if item is not None and item not in seen:
                out.append(item)
                seen.add(item)
                if len(out)==depth:
                    return out
    return out[:depth]


def als_directory(work, cutoff, settings, modulo):
    path = Path("data/raw/history.parquet").resolve()
    stat = path.stat()
    key = hashlib.sha256(json.dumps([str(path),stat.st_size,stat.st_mtime_ns,cutoff,settings,modulo,
                                     "distinct-event-log-confidence-v1"],sort_keys=True).encode()).hexdigest()[:16]
    root = work/"als"/key
    root.mkdir(parents=True,exist_ok=True)
    return root,path


def fit_als(work, cutoff, settings, pilot=False):
    from implicit.cpu.als import AlternatingLeastSquares

    modulo = settings["pilot_user_modulo"] if pilot else 1
    root,path = als_directory(work,cutoff,settings,modulo)
    result_path = root/"fit.json"
    if result_path.exists():
        return root,json.loads(result_path.read_text(encoding="utf-8"))
    free = psutil.virtual_memory().available
    if free < (3 if pilot else 8)*2**30:
        raise MemoryError(f"Only {free/2**30:.1f} GiB available for ALS")
    begin = perf_counter()
    with duckdb.connect(str(root/"pairs.duckdb")) as con:
        con.execute("SET threads=4; SET memory_limit='4GB'; SET max_temp_directory_size='32GB'")
        con.execute("SET temp_directory=?",[str(root/"spill")])
        quote = path.as_posix().replace("'","''")
        con.execute(f"CREATE OR REPLACE VIEW history AS SELECT * FROM read_parquet('{quote}')")
        (matrix,users,items),build = profile(lambda:csr_interactions(
            con,cutoff,settings["event_weights"],settings["alpha"],modulo,
            cutoff-settings["history_hours"]*3600000000 if "history_hours" in settings else -(2**63)))
    iterations = []
    with threadpool_limits(limits=1,user_api="blas"):
        model = AlternatingLeastSquares(factors=settings["factors"],iterations=settings["iterations"],
            regularization=settings["regularization"],num_threads=settings["threads"],random_state=settings["seed"])
        _,fit = profile(lambda:model.fit(matrix,show_progress=False,
                        callback=lambda _,elapsed,__:iterations.append(float(elapsed))))
    for name,value in (("users",users),("items",items),("user_factors",model.user_factors),("item_factors",model.item_factors)):
        np.save(root/f"{name}.npy",value,allow_pickle=False)
    stats = {"cutoff_us":cutoff,"pilot":pilot,"user_modulo":modulo,"users":len(users),"items":len(items),
             "nnz":matrix.nnz,"csr":build,"fit":fit,"iterations_seconds":iterations,"settings":settings,
             "available_ram_bytes":free,"wall_seconds":perf_counter()-begin,
             "factor_bytes":model.user_factors.nbytes+model.item_factors.nbytes,"path":str(root)}
    save_json(result_path,stats)
    print(f"ALS cutoff {cutoff}: {matrix.nnz:,} pairs, fit {fit['seconds']:.1f}s",flush=True)
    return root,stats
