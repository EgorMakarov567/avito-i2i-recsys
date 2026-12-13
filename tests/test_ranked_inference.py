import numpy as np
import pytest

from src.ranked_inference import score_block
from src.ranking_features import build_feature_stats
from test_ranking_features import feature_database


def test_repeat_scoring_reorders_full_feature_block(feature_database):
    con = feature_database
    build_feature_stats(con,100)

    class Predictor:
        def feature_name(self):
            return ["ui_views", "item_cold"]

        def feature_importance(self):
            return [1, 0]

        def predict(self, rows, **kwargs):
            assert rows.dtype == np.float32
            return -rows[:,0]

    result,heuristic,rows,_,replica = score_block(con,100,Predictor(),{
        "depth":300,"use_model":True,"blend_model_weight":1.0,"parameters":{"n_jobs":2}},True)
    assert result == replica == {"r":[3,2]}
    assert heuristic == {"r":[2,3]} and rows == 2
    con.execute("DELETE FROM catalog WHERE item_id=3")
    with pytest.raises(ValueError,match="join changed row count"):
        score_block(con,100,Predictor(),{
            "depth":300,"use_model":True,"blend_model_weight":1.0,"parameters":{"n_jobs":2}},False)
