"""唯一复算入口：从 144 礁 NOAA DHW 缓存、AIMS 全量备份与 BOM 气旋轨迹离线端到端重建全部数据、模型与图表。"""
from __future__ import annotations

import argparse
import importlib.metadata
import os
import subprocess
import sys

from data_sources import AUDIT, CUTOFF, PROCESSED, ROOT, SEED, TABLES, json_dump, sha


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch-noaa", action="store_true")
    parser.add_argument("--fetch-global", action="store_true")
    parser.add_argument("--analysis-only", action="store_true")
    parser.add_argument("--check-reproducibility", action="store_true")
    args = parser.parse_args()

    files = list(PROCESSED.glob("*.csv")) + list(TABLES.glob("table_S*.csv"))
    before = {str(f.relative_to(ROOT)): sha(f) for f in files}

    jobs = [
        ["fetch_noaa_dhw.py"] + ([] if args.fetch_noaa else ["--offline-only"]),
        ["fetch_global_and_cmip6.py"] + ([] if args.fetch_global else ["--offline-only"]),
        ["build_storm_exposure.py"],
        ["prepare_timing_inputs.py"],
        ["04_build_event_responses.py"],
        ["05_run_cover_models.py"],
        ["run_recovery_composition.py"],
        ["run_global_validation.py"],
        ["run_cmip6_projection.py"],
        ["build_data_dictionary.py"],
    ]
    if not args.analysis_only:
        jobs.append(["06_generate_figures.py"])

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    for job in jobs:
        print(f"运行阶段：{job[0]}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / job[0]), *job[1:]], check=True, cwd=ROOT, env=env)

    if args.check_reproducibility:
        changed = [name for name, h in before.items() if not (ROOT / name).exists() or sha(ROOT / name) != h]
        json_dump(dict(n_compared=len(before), changed=changed, passed=not changed), AUDIT / "reproducibility_check.json")
        assert not changed, f"复算结果发生变化: {changed}"

    versions = {
        x: importlib.metadata.version(x)
        for x in ["pandas", "numpy", "scipy", "statsmodels", "matplotlib", "pyproj", "python-docx", "xarray", "netCDF4", "geopandas"]
    }
    json_dump(
        dict(
            python=sys.version,
            packages=versions,
            cutoff=CUTOFF,
            seed=SEED,
            source_manifest_sha256=sha(ROOT / "data" / "source_manifest.csv"),
        ),
        AUDIT / "runtime_versions.json",
    )
    print("全量数据、统计模型与图表重建完成。", flush=True)


if __name__ == "__main__":
    main()
