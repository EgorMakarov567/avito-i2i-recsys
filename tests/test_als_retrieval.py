import duckdb
import numpy as np

from src.als_retrieval import csr_interactions, exact_group, merge_sources


def test_als_sparse_weights_are_pre_cutoff_with_compact_signed_ids(tmp_path):
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE history AS SELECT * FROM (VALUES
              (-4,8,'view',80),(-4,8,'view',80),(-4,8,'favorite',90),
              (-4,8,'first_text_message',100),(7,-9,'view',99),(7,5,'view',101)
            ) t(user_id,item_id,event_type,event_time_offset_us)
            """)
        matrix,users,items = csr_interactions(con,100,[1,3,5],2.0)
    assert users.tolist() == [-4,7]
    assert items.tolist() == [-9,8]
    assert matrix.nnz==2 and matrix.dtype == np.dtype("float32")
    np.testing.assert_allclose(matrix.data,1+2*np.log1p([4,1]))


def test_exact_search_resolves_ties_and_respects_block_list():
    actual,_ = exact_group(np.array([[1.,0.]],dtype=np.float32),
                           np.array([-3,-2,7,9],dtype=np.int32),
                           np.array([[1.,0.],[1.,0.],[2.,0.],[1.,0.]],dtype=np.float32),
                           [np.array([7])],2,2)
    assert actual == [[-3,-2]]
    assert merge_sources([1,2,3,4],[[3,8],[9,8]],1,5)==[1,3,9,2,8]
