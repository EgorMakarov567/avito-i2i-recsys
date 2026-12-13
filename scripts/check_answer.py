import argparse
import json
from pathlib import Path

import duckdb

from src.experiments import check_submission
from src.ranking_data import load_config


def verify(path: Path, data: Path, reference: dict, fallback: bool):
    with duckdb.connect() as con:
        con.execute("SET threads=2; SET memory_limit='2GB'")
        for relation, name in (("catalog", "catalog"), ("history", "history"), ("public_requests", "requests")):
            parquet = (data / f"{name}.parquet").resolve().as_posix().replace("'", "''")
            con.execute(f"CREATE VIEW {relation} AS SELECT * FROM read_parquet('{parquet}')")
        con.execute("""
            CREATE VIEW requests AS SELECT r.*, c.microcat_id, c.region_id
            FROM public_requests r LEFT JOIN catalog c ON c.item_id=r.anchor_item_id;

            CREATE VIEW blocked AS
            SELECT h.user_id, h.item_id FROM history h SEMI JOIN public_requests r USING (user_id)
            WHERE h.event_type='first_text_message' AND h.event_time_offset_us<0;
            """)
        checked = check_submission(con, path)
    prefix = "fallback" if fallback else "answer"
    if checked["requests"] != reference["public_requests"]:
        raise ValueError("CSV request count differs from the release configuration")
    if checked["file_bytes"] != reference[f"{prefix}_bytes"] or checked["sha256"] != reference[f"{prefix}_sha256"]:
        raise ValueError(f"CSV size or SHA-256 differs from the release reference ({checked['sha256']})")
    return checked


def main():
    parser = argparse.ArgumentParser(description="Check release CSV against raw Parquet and its expected SHA-256")
    parser.add_argument("answer", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--config", type=Path, default=Path("configs/final.toml"))
    parser.add_argument("--fallback", action="store_true")
    args = parser.parse_args()
    try:
        result = verify(args.answer, args.data_dir, load_config(args.config)["reference"], args.fallback)
    except (ValueError, OSError, duckdb.Error) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
