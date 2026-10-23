#!/usr/bin/env python3
"""AutoCodeRover (ACR) runner — container-per-task (env-parity).

Difference from the old runner (the old "local-issue on a bare GitHub clone"
runner): each task's repo is materialized FROM THAT TASK'S OFFICIAL SWEBENCH ERA
IMAGE (effbench/oh-sweb:<iid>, built on the box), so ACR sees the exact repo state
+ base_commit that the grading harness uses — the same env-parity the in-image v3
agents (goose/mini/opencode) get. ACR itself still runs on the HOST in acr-venv
(litellm -> vLLM via the proxy); we drive its Docker-free local-issue patch-gen
and skip ACR's own regression phase (we grade with the official swebench harness).

WHY host-side (not inside the era container): ACR is a heavy Python app pinned to
its own venv; the era images have arbitrary python versions. So we EXTRACT the era
image's /testbed per task (docker create + cp) as ACR's --local-repo. "Container
per task" = the repo source is that task's official container image.

RUNS ON THE BOX (needs Docker + the effbench/oh-sweb era images + acr-venv +
auto-code-rover present locally). NOT the pod (pods lack nested docker). Mirrors
runner.py: per-lane run-id sidecar (proxy per-instance attribution), cell dir
results/acr__{cache_cfg}/, predictions.jsonl + run_meta.jsonl. Supports --shard
i/k for parallel lanes (each lane own --proxy port + --run-id-file).

Usage (one lane, on the box):
  /home/ubuntu/acr-venv/bin/python scripts/run_acr.py \
      --acr-dir /home/ubuntu/auto-code-rover \
      --instances configs/instances_ext39.txt --shard 0/6 \
      --model litellm-openai/served-model \
      --proxy http://localhost:8040/v1 --api-key local \
      --run-id-file results/.acr_run_id_A --cache-cfg qwen_ext39 --out results
"""
import argparse, glob, json, os, subprocess, sys, time
from pathlib import Path


def sh(cmd, **kw):
    return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acr-dir", required=True, help="clone of AutoCodeRoverSG/auto-code-rover")
    ap.add_argument("--dataset", default="princeton-nlp/SWE-bench_Verified")
    ap.add_argument("--split", default="test")
    ap.add_argument("--instances", required=True, help="comma ids or a file (one id/line)")
    ap.add_argument("--shard", default="", help="i/k -> this lane runs instances where index%k==i")
    ap.add_argument("--model", default="litellm-openai/served-model")
    ap.add_argument("--model-temperature", type=float, default=0.0)
    ap.add_argument("--proxy", required=True, help="OpenAI-compatible base url (-> OPENAI_API_BASE_URL)")
    ap.add_argument("--api-key", default="local")
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache-cfg", default="qwen_ext39")
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--run-id-file", default="results/.current_run_id")
    ap.add_argument("--workroot", default=os.path.expanduser("~/oh_work"),
                    help="materialized per-instance repos from prep_oh_sweb.sh — {workroot}/{iid} is the "
                         "official swebench /testbed (git repo at base_commit). The era image's own "
                         "/testbed is an empty runtime-mount symlink, so we copy from here (same repo).")
    ap.add_argument("--era-prefix", default="effbench/oh-sweb:",
                    help="reproducer image = <era-prefix><iid>; the runner exports it as ACR_ERA_IMAGE so "
                         "the patched PlainTask.execute_reproducer runs tests IN that container per instance.")
    ap.add_argument("--timeout", type=int, default=1800, help="per-instance ACR timeout (s)")
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset(args.dataset, split=args.split)
    by_id = {r["instance_id"]: r for r in ds}

    inst_arg = args.instances
    if Path(inst_arg).exists():
        instances = [l.strip() for l in Path(inst_arg).read_text().splitlines() if l.strip()]
    else:
        instances = [s.strip() for s in inst_arg.split(",") if s.strip()]
    if args.shard:                                  # interleaved sharding, matches runner --shard
        i, k = (int(x) for x in args.shard.split("/"))
        instances = [x for n, x in enumerate(instances) if n % k == i]

    acr_dir = Path(args.acr_dir).resolve()
    cell = (Path(args.out) / f"acr__{args.cache_cfg}").resolve()
    cell.mkdir(parents=True, exist_ok=True)
    preds_path = cell / "predictions.jsonl"
    meta_path = cell / "run_meta.jsonl"
    run_id_file = Path(args.run_id_file); run_id_file.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if preds_path.exists():
        done = {json.loads(l)["instance_id"] for l in preds_path.read_text().splitlines() if l.strip()}

    sys.path.insert(0, str(acr_dir))
    try:
        from app.post_process import get_final_patch_path
    except Exception:
        get_final_patch_path = None

    base_env = dict(os.environ)
    for k_ in ("OPENAI_API_BASE_URL", "OPENAI_API_BASE", "OPENAI_BASE_URL"):
        base_env[k_] = args.proxy
    base_env["OPENAI_KEY"] = args.api_key
    base_env["OPENAI_API_KEY"] = args.api_key
    base_env["PYTHONPATH"] = str(acr_dir)

    def prepare_repo_from_workspace(inst):
        """CONTAINER-PER-TASK repo = the materialized official /testbed for this instance
        (prep_oh_sweb.sh docker-cp'd it out of the swebench base image → git repo at
        base_commit). Copy it so ACR can edit/commit without touching the shared workspace."""
        iid = inst["instance_id"]
        src = Path(args.workroot) / iid
        if not (src / ".git").exists():
            raise RuntimeError(f"workspace repo missing/not-git: {src} "
                               f"(run prep_oh_sweb.sh / materialize ext39 workspaces)")
        work = cell / "_work" / iid / "repo"
        if work.exists():
            sh(["rm", "-rf", str(work)])
        work.parent.mkdir(parents=True, exist_ok=True)
        sh(["cp", "-a", str(src), str(work)])            # full copy incl .git
        # clean baseline at base_commit (keep .git so ACR's is_git_repo() is True and diffs vs base)
        sh(["git", "-C", str(work), "reset", "--hard"])
        sh(["git", "-C", str(work), "clean", "-fd"])
        return work

    for iid in instances:
        if iid in done:
            print(f"[acr] {iid} already done, skipping", flush=True); continue
        if iid not in by_id:
            print(f"[acr] {iid} not in dataset, skipping", flush=True); continue
        inst = by_id[iid]
        run_id = f"acr/{iid}/{args.attempt}/{args.cache_cfg}"
        run_id_file.write_text(run_id)
        # v3 docker-per-instance: PlainTask.execute_reproducer runs the reproducer INSIDE this
        # instance's era container (patched into ACR's task.py). Tell it which image to use.
        base_env["ACR_ERA_IMAGE"] = f"{args.era_prefix}{iid}"
        print(f"[acr] {iid} ...", flush=True)

        W = cell / "_work" / iid; W.mkdir(parents=True, exist_ok=True)
        out_dir = W / "acr_out"; out_dir.mkdir(parents=True, exist_ok=True)
        issue_file = W / "issue.txt"; issue_file.write_text(inst["problem_statement"] or "")

        t0 = time.time(); timed_out, rc, patch, patch_path = False, -1, "", None
        logf = W / "acr.log"
        try:
            repo = prepare_repo_from_workspace(inst)
            cmd = [sys.executable, "app/main.py", "local-issue",
                   "--output-dir", str(out_dir), "--model", args.model,
                   "--model-temperature", str(args.model_temperature),
                   "--task-id", iid, "--local-repo", str(repo),
                   "--issue-file", str(issue_file)]
            with logf.open("w") as fh:
                fh.write(f"$ {' '.join(cmd)}\n"); fh.flush()
                try:
                    rc = subprocess.run(cmd, env=base_env, cwd=str(acr_dir), stdout=fh,
                                        stderr=subprocess.STDOUT, timeout=args.timeout).returncode
                except subprocess.TimeoutExpired:
                    timed_out, rc = True, 124; fh.write(f"\n[TIMEOUT {args.timeout}s]\n")
            # harvest ACR's extracted patch
            expr_dirs = [d for d in glob.glob(str(out_dir / "*")) if Path(d).is_dir()]
            if expr_dirs:
                expr = sorted(expr_dirs)[-1]
                if get_final_patch_path is not None:
                    try: patch_path = get_final_patch_path(expr)
                    except Exception: patch_path = None
                if not patch_path:
                    cands = sorted(glob.glob(os.path.join(expr, "**", "extracted_patch_*.diff"), recursive=True))
                    patch_path = cands[-1] if cands else None
            if patch_path and Path(patch_path).exists():
                patch = Path(patch_path).read_text()
        except Exception as e:
            logf.open("a").write(f"\n[RUNNER ERROR] {e}\n"); rc = -2

        with preds_path.open("a") as fh:
            fh.write(json.dumps({"instance_id": iid,
                                 "model_name_or_path": "served-model+acr",
                                 "model_patch": patch}) + "\n")
        with meta_path.open("a") as fh:
            fh.write(json.dumps({"run_id": run_id, "instance_id": iid, "agent": "acr",
                                 "cache_cfg": args.cache_cfg, "attempt": args.attempt,
                                 "wall_clock_s": time.time() - t0, "timed_out": timed_out,
                                 "returncode": rc, "patch_nonempty": bool(patch.strip()),
                                 "patch_path": str(patch_path) if patch_path else None}) + "\n")
        # free per-task work repo (era /testbed copies are big); keep acr_out + logs
        sh(["rm", "-rf", str(W / "repo")])
        print(f"[acr] {iid} done: nonempty={bool(patch.strip())} rc={rc}", flush=True)

    print(f"done -> {preds_path}")


if __name__ == "__main__":
    main()
