import duckdb
import numpy as np

from src import ranked_inference


class TwoFeatureBooster:
    def feature_name(self):
        return ["als_feature", "base_feature"]

    def feature_importance(self):
        return [1, 1]

    def predict(self, matrix, num_threads):
        return 3 * matrix[:, 0] + matrix[:, 1]


def test_supplemental_features_preserve_the_model_feature_order(monkeypatch):
    monkeypatch.setattr(ranked_inference, "feature_query", lambda _: "SELECT * FROM feature_pool")
    settings = {"depth": 300, "blend_model_weight": 1, "use_model": True, "parameters": {"n_jobs": 1}}
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE feature_pool AS SELECT *, fusion_rank AS rank FROM
                (VALUES ('r', 5, 1, 2), ('r', 7, 2, 1))
                t(request_id,candidate_item_id,fusion_rank,base_feature)
            """)
        ranks, prior, count, _, repeated = ranked_inference.score_block(
            con, 0, TwoFeatureBooster(), settings, repeat=True,
            supplemental=(("als_feature",), lambda requests, items: (items == 7).astype(np.float32)[:, None] * 2),
        )
    assert count == 2
    assert prior == {"r": [5, 7]}
    assert ranks == repeated == {"r": [7, 5]}
