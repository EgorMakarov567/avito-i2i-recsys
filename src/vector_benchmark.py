from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from src.als_retrieval import exact_group
from src.retrieval_profile import profile


def latency_summary(durations):
    a = np.asarray(durations)*1000
    return {"p50_ms":float(np.quantile(a,.5)),"p95_ms":float(np.quantile(a,.95)),
            "p99_ms":float(np.quantile(a,.99)),"queries_per_second":float(1000/np.mean(a))}


def vector_benchmark(groups, k, use_faiss=True):
    rows = {}
    if use_faiss:
        import faiss
        faiss.omp_set_num_threads(4)
    with threadpool_limits(limits=4,user_api="blas"):
        for band,(ids,factors,q,blocked) in groups.items():
            # Compare the same eligible vectors and 30 deterministic perturbed query directions.
            eligible = ~np.isin(ids,blocked)
            ids,vectors = ids[eligible],np.ascontiguousarray(factors[eligible])
            if not len(ids):
                continue
            random = np.random.default_rng(42)
            queries = q[None,:]+random.standard_normal((30,len(q)),dtype=np.float32)*.05
            queries /= np.linalg.norm(queries,axis=1,keepdims=True)
            truth,wall = [],[]
            for vector in queries:
                start = perf_counter()
                found,_ = exact_group(vector[None,:],ids,vectors,[np.empty(0,dtype=np.int32)],k)
                wall.append(perf_counter()-start)
                truth.append(set(found[0]))
            rows[band] = {"size":len(ids),"queries":len(queries),"numpy":{
                **latency_summary(wall),"index_bytes":vectors.nbytes,"index_build_seconds":0}}
            if use_faiss:
                def build():
                    flat = faiss.IndexFlatIP(vectors.shape[1])
                    flat.add(vectors)
                    return flat
                index,timing = profile(build)
                times,overlap = [],[]
                for vector,gold in zip(queries,truth):
                    start = perf_counter()
                    _,hits = index.search(vector[None,:],k)
                    times.append(perf_counter()-start)
                    overlap.append(len(gold.intersection(ids[hits[0][hits[0]>=0]]))/len(gold))
                rows[band]["faiss_flat"] = {**latency_summary(times),"index_build_seconds":timing["seconds"],
                                           "peak_rss_bytes":timing["peak_rss_bytes"],
                                           "index_bytes":int(faiss.serialize_index(index).nbytes),
                                           "neighbor_overlap_with_exact":float(np.mean(overlap))}
    return rows
