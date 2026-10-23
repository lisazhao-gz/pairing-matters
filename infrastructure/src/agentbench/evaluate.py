"""Grade predictions with the official SWE-bench harness.

The harness writes its report + per-instance eval logs into the CWD, which in the
Docker-era topology is *inside the grade container* and therefore lost when that
container is removed (we used to hand-`docker cp` every report out). So after the
run we persist both into the prediction's cell dir — `results/{agent}__{cache_cfg}/`
— which IS host-mounted. That also puts `report.json` exactly where analyze.py
expects it, so the grade→analyze handoff needs no manual move.
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--dataset", default="princeton-nlp/SWE-bench_Verified")
    p.add_argument("--max-workers", type=int, default=8)
    p.add_argument("--run-id", default="effbench")
    args = p.parse_args()

    cell = Path(args.predictions).resolve().parent   # results/{agent}__{cache_cfg}/ (mounted)
    cwd = Path.cwd()
    before = set(glob.glob(str(cwd / f"*{args.run_id}.json")))

    cmd = [
        sys.executable, "-m", "swebench.harness.run_evaluation",
        "--dataset_name", args.dataset,
        "--predictions_path", args.predictions,
        "--max_workers", str(args.max_workers),
        "--run_id", args.run_id,
    ]
    print(" ".join(cmd), flush=True)
    rc = subprocess.call(cmd)

    # --- persist the report into the cell dir (mounted -> survives container removal) ---
    reports = sorted(glob.glob(str(cwd / f"*{args.run_id}.json")))
    if reports:
        src = Path(max(reports, key=lambda f: Path(f).stat().st_mtime))
        shutil.copy2(src, cell / "report.json")          # what analyze.py reads
        shutil.copy2(src, cell / src.name)               # keep the harness's original name too
        try:
            d = json.loads(src.read_text())
            print(f">>> report -> {cell/'report.json'} | resolved "
                  f"{d.get('resolved_instances')}/{d.get('submitted_instances')}", flush=True)
        except Exception:
            print(f">>> report -> {cell/'report.json'}", flush=True)
    else:
        print(f"!! no harness report matching *{args.run_id}.json in {cwd} "
              f"(grading may have failed)", flush=True)

    # --- persist per-instance eval logs (tests_status etc.) — also container-local otherwise ---
    logs = cwd / "logs" / "run_evaluation" / args.run_id
    if logs.exists():
        dest = cell / "eval_logs"
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(logs, dest, dirs_exist_ok=True)
        print(f">>> eval logs -> {dest}", flush=True)

    # --- reverse-apply detector -----------------------------------------------------------
    # If a patch contains hunks that are ALREADY applied in the eval container (leaked
    # env-setup edits, or a binary that breaks `git apply`), the harness's GNU `patch`
    # fallback prints "Assuming -R" and REVERTS the whole diff — the instance is then
    # graded on BASE code while the report still says patch_successfully_applied: true.
    # (11 GLM v3 runs were silently false-negatived this way, 2026-07-27.) Any hit here
    # means the grade for that instance is INVALID and must be re-run with a clean patch.
    reverse_applied = []
    scan_root = dest if logs.exists() else None
    if scan_root is not None:
        for log_f in sorted(scan_root.rglob("run_instance.log")):
            try:
                if "Assuming -R" in log_f.read_text(errors="replace"):
                    reverse_applied.append(log_f.parent.name)
            except OSError:
                pass
    if reverse_applied:
        sidecar = cell / "reverse_applied_ids.json"
        sidecar.write_text(json.dumps(reverse_applied, indent=1))
        print("!! REVERSE-APPLY DETECTED — these grades are INVALID (patch was reverted, "
              f"tests ran on base code): {' '.join(reverse_applied)}", flush=True)
        print(f"!! ids written to {sidecar}; strip the already-applied hunks/binaries and "
              "re-grade before quoting this cell", flush=True)

    raise SystemExit(rc)


if __name__ == "__main__":
    main()
