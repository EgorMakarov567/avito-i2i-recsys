import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parents[1]


def run_cli(directory, module, *args):
    return subprocess.run([sys.executable, "-m", module, *args], cwd=directory,
                          env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True, timeout=60)


def write_fixture(directory):
    raw = directory / "data" / "raw"
    raw.mkdir(parents=True)
    with duckdb.connect() as con:
        con.execute("""
            COPY (SELECT item_id,1 microcat_id,1 region_id,1 location_id FROM range(1,4) t(item_id)) TO ?;
            """, [str(raw / "catalog.parquet")])
        con.execute("""
            COPY (SELECT *,1 microcat_id,1 region_id,1 location_id FROM (VALUES
                (7,1,'view',-172800000001),(7,2,'favorite',-173000000000),(7,2,'first_text_message',-172799999999)
            ) t(user_id,item_id,event_type,event_time_offset_us)) TO ?
            """, [str(raw / "history.parquet")])
        con.execute("""
            COPY (SELECT 'r_7_1' request_id,8 user_id,1 anchor_item_id,-1 anchor_view_offset_us) TO ?
            """, [str(raw / "requests.parquet")])
    configs = directory / "configs"
    configs.mkdir()
    (configs / "baseline.toml").write_bytes((ROOT / "configs/baseline.toml").read_bytes())
    return configs


def test_frozen_candidate_export_needs_no_previous_experiment_reports(tmp_path):
    configs = write_fixture(tmp_path)
    retrieval = (ROOT / "configs/retrieval.toml").read_text(encoding="utf-8")
    ref_sha = hashlib.sha256(b"r_7_1").hexdigest()
    old_sha = "187fa1d2f507f538499e191cd476ab3551dec71171a37ae05a974f71aae99ccc"
    (configs / "retrieval.toml").write_text(retrieval.replace(old_sha, ref_sha), encoding="utf-8")
    (configs / "final.toml").write_text('[retrieval]\nmethod="priority_multi"\n'
                                        'sources=["history", "popularity"]\n'
                                        '[reference]\nvalidation_requests=1\n', encoding="utf-8")
    prepared = run_cli(tmp_path, "scripts.validate", "--split", "validation", "submission")
    assert prepared.returncode == 0, prepared.stderr
    result = run_cli(tmp_path, "scripts.retrieve", "--final-config", "configs/final.toml")
    assert result.returncode == 0, result.stderr
    summary = json.loads((tmp_path / "artifacts/retrieval/summary.json").read_text(encoding="utf-8"))
    assert summary["winner"] == "priority_multi"
    assert summary["candidate_pool"]["rows"] >= 1
    assert list(summary["experiments"]) == ["combined_priority_multi"]


def test_submission_cli_rejects_an_eligible_csv_with_a_different_hash(tmp_path):
    configs = write_fixture(tmp_path)
    approved = b"request_id,item_ids\nr_7_1,2\n"
    digest = hashlib.sha256(approved).hexdigest()
    (configs / "final.toml").write_text(f'[reference]\npublic_requests=1\nanswer_bytes={len(approved)}\n'
                                        f'answer_sha256="{digest}"\n', encoding="utf-8")
    answer = tmp_path / "answer.csv"
    answer.write_bytes(b"request_id,item_ids\nr_7_1,3\n")
    rejected = run_cli(tmp_path, "scripts.check_answer", "answer.csv")
    assert rejected.returncode != 0 and "SHA-256" in rejected.stderr
    answer.write_bytes(approved)
    accepted = run_cli(tmp_path, "scripts.check_answer", "answer.csv")
    assert accepted.returncode == 0, accepted.stderr
    assert json.loads(accepted.stdout)["sha256"] == digest
