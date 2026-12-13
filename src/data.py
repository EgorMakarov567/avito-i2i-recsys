from pathlib import Path

import duckdb


SCHEMAS = {
    "catalog": ("item_id", "microcat_id", "location_id", "region_id"),
    "history": ("user_id", "item_id", "event_type", "event_time_offset_us",
                "microcat_id", "location_id", "region_id"),
    "requests": ("request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"),
}


def validate_data(con: duckdb.DuckDBPyConnection, directory: Path) -> dict:
    """Register read-only Parquet views and validate their public data contract."""
    result = {}
    for name, required in SCHEMAS.items():
        path = (directory / f"{name}.parquet").resolve()
        if not path.is_file():
            raise ValueError(f"Missing input: {path.name}")
        quoted = str(path).replace("'", "''")
        con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{quoted}')")
        schema = {row[0]: row[1] for row in con.execute(f"DESCRIBE {name}").fetchall()}
        missing = set(required) - schema.keys()
        if missing:
            raise ValueError(f"{name}: missing columns {sorted(missing)}")
        for column in required:
            expected = ("VARCHAR",) if column == "event_type" else (
                "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT")
            if column == "request_id":
                expected += ("VARCHAR",)
            if schema[column] not in expected:
                raise ValueError(f"{name}.{column}: invalid type {schema[column]}")
        expressions = ["count(*) AS rows"]
        for column in required:
            expressions.append(f"count(*) FILTER (WHERE {column} IS NULL) AS {column}_nulls")
            if column not in ("event_type", "request_id"):
                expressions.extend([f"min({column}) AS {column}_min", f"max({column}) AS {column}_max"])
            if column.endswith("_id") and schema[column] != "VARCHAR":
                expressions.append(f"count(*) FILTER (WHERE {column}<0) AS {column}_negative")
        cursor = con.execute(f"SELECT {', '.join(expressions)} FROM {name}")
        stats = dict(zip([x[0] for x in cursor.description], cursor.fetchone()))
        if any(value for key, value in stats.items() if key.endswith("_nulls") and key != "region_id_nulls"):
            raise ValueError(f"{name}: null required values")
        if stats["rows"] == 0:
            raise ValueError(f"{name}: empty input")
        if name != "history":
            key = "item_id" if name == "catalog" else "request_id"
            unique = con.execute(f"SELECT count(DISTINCT {key}) FROM {name}").fetchone()[0]
            stats["unique_keys"] = unique
            stats["duplicate_keys"] = stats["rows"] - unique
            if unique != stats["rows"]:
                raise ValueError(f"{name}: duplicate {key}")
        else:
            invalid = con.execute("SELECT count(*) FROM history WHERE event_type NOT IN ('view','favorite','first_text_message')").fetchone()[0]
            if invalid:
                raise ValueError("history: unknown event_type")
        meta = con.execute("SELECT num_rows, num_row_groups FROM parquet_file_metadata(?)", [str(path)]).fetchone()
        result[name] = {**stats, "schema": schema, "file_bytes": path.stat().st_size,
                        "metadata_rows": meta[0], "row_groups": meta[1]}
    return result
