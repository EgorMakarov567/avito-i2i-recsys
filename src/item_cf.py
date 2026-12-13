import duckdb


def build_cf(con: duckdb.DuckDBPyConnection, settings: dict) -> int:
    views, favorites, messages = (int(value) for value in settings["event_weights"])
    k1, b = float(settings["bm25_k1"]), float(settings["bm25_b"])
    limit = int(settings["neighbor_limit"])
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE cf_tf AS
        SELECT e.user_id,e.item_id,any_value(microcat_id) AS microcat_id,
            any_value(region_id) AS region_id,any_value(bucket) AS bucket,
            sum(CASE event_type WHEN 'view' THEN {views}
                WHEN 'favorite' THEN {favorites} ELSE {messages} END)::BIGINT AS tf
        FROM graph_events e GROUP BY user_id,item_id ORDER BY bucket;

        CREATE OR REPLACE TABLE cf_items AS
        SELECT item_id,row_number() OVER (ORDER BY item_id)::INTEGER AS item_idx,sum(tf)::BIGINT AS item_length
        FROM cf_tf GROUP BY item_id;

        CREATE OR REPLACE TABLE cf_buyers AS
        SELECT user_id,row_number() OVER (ORDER BY user_id)::INTEGER AS buyer_idx,count(*) AS user_degree
        FROM cf_tf GROUP BY user_id;

        CREATE OR REPLACE TABLE cf_links (
            source VARCHAR,seed_item_id INTEGER,item_id INTEGER,raw_score DOUBLE,
            normalized_score DOUBLE,support BIGINT,neighbor_rank BIGINT
        );
        """)
    item_count, mean_length = con.execute("SELECT count(*),avg(item_length) FROM cf_items").fetchone()
    if not item_count:
        return 0
    pair_rows = 0
    for bucket in range(8):
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE vectors AS
            SELECT i.item_idx,u.buyer_idx,p.microcat_id,p.region_id,
              round(100000.0*ln(1+p.tf)/sqrt(1+ln(u.user_degree)))::BIGINT AS weighted,
              round(100000.0*ln(1+({item_count}-u.user_degree+0.5)/(u.user_degree+0.5)) *
                  p.tf*({k1}+1)/(p.tf+{k1}*(1-{b}+{b}*i.item_length/{float(mean_length)})))::BIGINT AS bm25
            FROM (SELECT * FROM cf_tf WHERE bucket={bucket}) p
            JOIN cf_items i USING (item_id) JOIN cf_buyers u USING (user_id);

            CREATE OR REPLACE TEMP TABLE vectors_seed AS
            SELECT v.* FROM vectors v
            SEMI JOIN (SELECT i.item_idx FROM cf_items i SEMI JOIN seed_items s USING (item_id)) s USING (item_idx);

            CREATE OR REPLACE TEMP TABLE item_norms AS
            SELECT item_idx,count(*) AS n,sum(weighted*weighted)::DOUBLE AS weighted,
                sum(bm25*bm25)::DOUBLE AS bm25
            FROM vectors GROUP BY item_idx;

            CREATE OR REPLACE TEMP TABLE intersections AS
            SELECT s.item_idx AS seed_idx,v.item_idx,count(*) AS support,
                sum(s.weighted*v.weighted)::DOUBLE AS weighted,sum(s.bm25*v.bm25)::DOUBLE AS bm25
            FROM vectors_seed s JOIN vectors v USING (buyer_idx,microcat_id,region_id)
            WHERE s.item_idx<>v.item_idx GROUP BY s.item_idx,v.item_idx;
            """)
        pair_rows += con.execute("SELECT count(*) FROM intersections").fetchone()[0]
        con.execute(f"""
            INSERT INTO cf_links
            WITH scores AS (
                SELECT m.source,s.item_id AS seed_item_id,i.item_id,m.dot AS raw_score,
                    m.dot/nullif(sqrt(m.a_norm*m.b_norm),0) AS normalized_score,p.support
                FROM intersections p JOIN item_norms a ON p.seed_idx=a.item_idx
                JOIN item_norms b ON p.item_idx=b.item_idx
                JOIN cf_items s ON p.seed_idx=s.item_idx JOIN cf_items i ON p.item_idx=i.item_idx,
                LATERAL (VALUES ('cf_binary',p.support::DOUBLE,a.n::DOUBLE,b.n::DOUBLE),
                                ('cf_weighted',p.weighted,a.weighted,b.weighted),
                                ('cf_bm25',p.bm25,a.bm25,b.bm25)) m(source,dot,a_norm,b_norm)
            )
            SELECT *,row_number() OVER (PARTITION BY source,seed_item_id
                ORDER BY normalized_score DESC,support DESC,item_id) AS neighbor_rank
            FROM scores WHERE normalized_score>0 QUALIFY neighbor_rank<={limit}
            """)
    con.execute("DROP TABLE cf_tf; DROP TABLE vectors; DROP TABLE vectors_seed; DROP TABLE intersections; DROP TABLE item_norms")
    return pair_rows
