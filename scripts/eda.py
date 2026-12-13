import argparse
import json
import platform
import shutil
import sys
from pathlib import Path

import duckdb
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eda import analyze
from src.report import render_report


def cpu_name() -> str:
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounded-memory public dataset EDA")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/eda"))
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(args.work_dir / "analysis.duckdb")) as con:
        con.execute("SET memory_limit = ?", [args.memory_limit])
        con.execute("SET threads = ?", [args.threads])
        con.execute("SET temp_directory = ?", [str(args.work_dir / "spill")])
        con.execute("SET max_temp_directory_size = '100GB'")
        con.execute("SET preserve_insertion_order = false")
        result = analyze(con, args.data_dir)
    result["environment"] = {
        "os": platform.platform(), "python": platform.python_version(),
        "cpu": cpu_name(),
        "duckdb": duckdb.__version__, "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(), "ram_bytes": psutil.virtual_memory().total,
        "available_ram_bytes_at_end": psutil.virtual_memory().available,
        "disk_free_bytes_at_end": shutil.disk_usage(args.work_dir).free,
        "memory_limit": args.memory_limit, "threads": args.threads,
    }
    (args.output_dir / "eda_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.output_dir / "eda_report.md").write_text(render_report(result), encoding="utf-8")


if __name__ == "__main__":
    main()
