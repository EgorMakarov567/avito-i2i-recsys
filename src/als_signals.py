from collections import defaultdict
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import pyarrow as pa
from threadpoolctl import threadpool_limits

from src.als_retrieval import exact_group, normalize
from src.collaborative import build_seeds


ALS_FEATURES = ("als_anchor_cosine","als_user_dot","als_seed_max_cosine","als_seed_mean_cosine",
                "als_seed_count","als_item_known","als_user_known")
ALS_SOURCES = ("item","user","multi")


class Embeddings:
    def __init__(self, path: Path):
        self.users = np.load(path/"users.npy",mmap_mode="r")
        self.items = np.load(path/"items.npy",mmap_mode="r")
        self.user_factors = np.load(path/"user_factors.npy",mmap_mode="r")
        self.item_factors = np.load(path/"item_factors.npy",mmap_mode="r")

    @staticmethod
    def locate(ids, queries):
        if not len(ids):
            return np.full(len(queries),-1,dtype=np.int32)
        index = np.searchsorted(ids,queries)
        clipped = np.minimum(index,len(ids)-1)
        return np.where((index<len(ids))&(ids[clipped]==queries),index,-1).astype(np.int32)

    def lookup(self, ids, user=False):
        keys,factors = (self.users,self.user_factors) if user else (self.items,self.item_factors)
        indices = self.locate(keys,ids)
        out = np.zeros((len(indices),factors.shape[1]),dtype=np.float32)
        found = indices>=0
        out[found] = factors[indices[found]]
        known = found & (np.linalg.norm(out,axis=1)>0)
        return out,known


def request_context(path,cutoff,settings,request_ids,blocked=True):
    with duckdb.connect() as con:
        con.execute("SET threads=4; SET memory_limit='3GB'")
        quoted = path.resolve().as_posix().replace("'","''")
        con.execute(f"ATTACH '{quoted}' AS temporal (READ_ONLY)")
        con.register("requested_ids",pa.table({"request_id":list(request_ids)}))
        con.execute("""
            CREATE TEMP VIEW requests AS SELECT * FROM temporal.main.requests SEMI JOIN requested_ids USING(request_id);
            CREATE TEMP VIEW catalog AS SELECT * FROM temporal.main.catalog;
            CREATE TEMP VIEW user_events AS SELECT e.* FROM temporal.main.user_events e
                SEMI JOIN (SELECT DISTINCT user_id FROM requests) r USING(user_id);
            """)
        build_seeds(con,cutoff,settings)
        reqs = {r[0]:r[1:] for r in con.execute("""
            SELECT request_id,user_id,anchor_item_id,microcat_id,region_id
            FROM requests ORDER BY request_id
            """).fetchall()}
        seed_map = defaultdict(list)
        for request,item,weight in con.execute("SELECT request_id,item_id,seed_weight FROM seeds ORDER BY request_id,item_id").fetchall():
            seed_map[request].append((item,weight))
        exclusions = {}
        if blocked:
            exclusions = dict(con.execute("""
                SELECT b.user_id,list(b.item_id ORDER BY b.item_id)
                FROM temporal.main.blocked b SEMI JOIN (SELECT DISTINCT user_id FROM requests) r USING(user_id)
                GROUP BY b.user_id
                """).fetchall())
    return reqs,seed_map,exclusions


def warm_groups(embeddings, keys):
    keys = sorted(set(k for k in keys if k[0] is not None and k[1] is not None))
    with duckdb.connect() as con:
        con.execute("SET threads=4; SET memory_limit='3GB'")
        con.register("warm_ids",pa.table({"item_id":embeddings.items}))
        con.register("wanted_groups",pa.table({"microcat_id":[a for a,_ in keys],"region_id":[b for _,b in keys]}))
        arrays = con.execute("""
            SELECT c.microcat_id,c.region_id,c.item_id
            FROM 'data/raw/catalog.parquet' c SEMI JOIN warm_ids USING(item_id)
            SEMI JOIN wanted_groups USING(microcat_id,region_id)
            ORDER BY microcat_id,region_id,item_id
            """).fetchnumpy()
    micro,region,items = (arrays[name] for name in ("microcat_id","region_id","item_id"))
    starts = np.flatnonzero(np.r_[True,(micro[1:]!=micro[:-1])|(region[1:]!=region[:-1])]) if len(items) else []
    return {(int(micro[a]),int(region[a])):items[a:b] for a,b in zip(starts,[*starts[1:],len(items)])}


def seed_vectors(embeddings, seed_map, queries):
    vectors = []
    for request in queries:
        seeds = seed_map.get(request,())
        ids = np.asarray([item for item,_ in seeds],dtype=np.int32)
        factors,known = embeddings.lookup(ids)
        weights = np.asarray([w for _,w in seeds],dtype=np.float32)
        vectors.append((normalize(factors[known]),weights[known]))
    return vectors


def retrieve(embeddings, context, k, benchmark=True):
    requests,seeds,blocked = context
    by_group = defaultdict(list)
    for req,(_,_,micro,region) in requests.items():
        if micro is not None and region is not None:
            by_group[micro,region].append(req)
    catalog = warm_groups(embeddings,by_group)
    candidates = {mode:{} for mode in ALS_SOURCES}
    sizes,latencies = [],[]
    representatives = {}
    with threadpool_limits(limits=4,user_api="blas"):
        for key,reqs in by_group.items():
            items = catalog.get(key)
            if items is None:
                continue
            factors,known = embeddings.lookup(items)
            ids,raw = items[known],factors[known]
            if not len(ids):
                continue
            unit = normalize(raw)
            sizes.append(len(ids))
            for offset in range(0,len(reqs),24):
                slice_ids = reqs[offset:offset+24]
                user,anchor = zip(*(requests[r][:2] for r in slice_ids))
                uf,ufound = embeddings.lookup(np.asarray(user),user=True)
                af,afound = embeddings.lookup(np.asarray(anchor))
                seeds_found = seed_vectors(embeddings,seeds,slice_ids)
                multi = np.array([np.average(v,axis=0,weights=w) if len(v) else np.zeros(raw.shape[1])
                                  for v,w in seeds_found],dtype=np.float32)
                mfound = np.asarray([bool(len(v)) for v,_ in seeds_found])
                excludes = [np.asarray([anchor[i],*blocked.get(user[i],[])],dtype=np.int32)
                            for i in range(len(slice_ids))]
                for mode,q,known,library in (("item",normalize(af),afound,unit),("user",uf,ufound,raw),
                                             ("multi",multi,mfound,unit)):
                    indices = np.flatnonzero(known)
                    if not len(indices):
                        continue
                    started = perf_counter()
                    found,_ = exact_group(q[indices],ids,library,[excludes[i] for i in indices],k)
                    elapsed = perf_counter()-started
                    latencies.append({"size":len(ids),"queries":len(indices),"seconds":elapsed,"source":mode})
                    candidates[mode].update((slice_ids[i],rows) for i,rows in zip(indices,found))
                    band = "small" if len(ids)<5000 else "medium" if len(ids)<100000 else "large"
                    current = representatives.get(band)
                    if benchmark and mode=="item" and (current is None or len(ids)>len(current[0])):
                        representatives[band]=(ids.copy(),library.copy(),q[indices[0]].copy(),excludes[indices[0]].copy())
    return candidates,sizes,latencies,representatives


def score_pairs(embeddings, context, request_ids, candidates):
    requests,seeds,_ = context
    unique,index = np.unique(request_ids,return_inverse=True)
    if set(unique)-requests.keys():
        raise ValueError("Incomplete request context for ALS features")
    users,anchors = zip(*(requests[req][:2] for req in unique))
    uf,ufound = embeddings.lookup(np.asarray(users),user=True)
    af,afound = embeddings.lookup(np.asarray(anchors))
    af = normalize(af)
    vectors = seed_vectors(embeddings,seeds,unique)
    dim = uf.shape[1]
    symbols = max((len(v) for v,_ in vectors),default=0)
    sx = np.zeros((len(unique),symbols,dim),dtype=np.float32)
    sw = np.zeros((len(unique),symbols),dtype=np.float32)
    for i,(v,w) in enumerate(vectors):
        sx[i,:len(v)],sw[i,:len(v)] = v,w
    means = np.divide((sx*sw[:,:,None]).sum(axis=1),sw.sum(axis=1)[:,None],
                      out=np.zeros_like(uf),where=sw.sum(axis=1)[:,None]>0)
    out = np.full((len(index),len(ALS_FEATURES)),np.nan,dtype=np.float32)
    for start in range(0,len(index),32768):
        end = min(start+32768,len(index))
        q = index[start:end]
        raw,known = embeddings.lookup(candidates[start:end])
        unit = normalize(raw)
        out[start:end,0] = np.where(known&afound[q],(af[q]*unit).sum(axis=1),np.nan)
        out[start:end,1] = np.where(known&ufound[q],(uf[q]*raw).sum(axis=1),np.nan)
        count = (sw[q]>0).sum(axis=1)
        if symbols:
            scores = np.einsum("qsd,qd->qs",sx[q],unit)
            out[start:end,2] = np.where(known&(count>0),np.max(np.where(sw[q]>0,scores,-np.inf),axis=1),np.nan)
            out[start:end,3] = np.where(known&(count>0),(means[q]*unit).sum(axis=1),np.nan)
        out[start:end,4:] = np.column_stack((count,known,ufound[q]))
    return out
