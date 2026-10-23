#!/usr/bin/env python3
"""Agentless pipeline runner for agent-effbench.

Agentless (OpenAutoCoder/Agentless) is the canonical NON-AGENTIC baseline: a
fixed localize->repair pipeline, not an open-ended tool loop. It does NOT fit
the per-workspace AgentAdapter shape (it's a multi-stage batch pipeline that
clones repos itself and is driven as several `python agentless/...` stages), so
it gets this dedicated runner instead of a one-line adapter.

We run it in MINIMAL, Docker-free, GREEDY mode:
  file-level LLM localization -> related elements -> edit locations (1 sample,
  temp 0) -> repair (1 greedy sample, diff format).
We SKIP:
  * the embedding-retrieval file augmentation (combine.py) -- needs a separate
    text-embedding endpoint; we use LLM file localization only and chain
    related_level directly off the file-level output (both carry `found_files`).
  * the regression/reproduction VALIDATION + reranking phases -- they need Docker
    (SWE-bench test execution) + ~40 samples. Not what this benchmark measures.
This isolates Agentless's deterministic ~4-LLM-calls/instance pipeline, the apt
efficiency comparison against the agents' variable tool loops.

Mirrors src/agentbench/runner.py conventions exactly:
  * writes run_id to the proxy's singleton sidecar (results/.current_run_id) so
    proxy.py attributes every LLM call to the right (agent,instance) -- which is
    why instances MUST run serially (num_threads 1).
  * cell dir results/agentless__{cache_cfg}/ with predictions.jsonl + run_meta.jsonl,
    same schema (model_name_or_path = "{model}+agentless", model_patch).

Usage (on the pod, where Agentless + its venv live):
  /workspace/agentless-venv/bin/python scripts/run_agentless.py \
      --agentless-dir /workspace/Agentless \
      --dataset princeton-nlp/SWE-bench_Verified --split test \
      --instances pallets__flask-5014 \
      --model served-model --backend openai \
      --proxy http://localhost:8010/v1 --api-key local \
      --cache-cfg vllm --out /workspace/results
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path


def run_stage(cmd, env, cwd, log_fh, timeout):
    """Run one pipeline stage; return (returncode, timed_out)."""
    log_fh.write(f"\n$ {' '.join(cmd)}\n"); log_fh.flush()
    try:
        p = subprocess.run(cmd, env=env, cwd=cwd, stdout=log_fh, stderr=subprocess.STDOUT,
                           timeout=timeout)
        return p.returncode, False
    except subprocess.TimeoutExpired:
        log_fh.write(f"\n[TIMEOUT after {timeout}s]\n"); log_fh.flush()
        return 124, True


def localize(stage_args, common, env, cwd, log_fh, timeout):
    return run_stage([sys.executable, "agentless/fl/localize.py", *stage_args, *common],
                     env, cwd, log_fh, timeout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agentless-dir", required=True, help="clone of OpenAutoCoder/Agentless")
    ap.add_argument("--dataset", default="princeton-nlp/SWE-bench_Verified")
    ap.add_argument("--split", default="test")
    ap.add_argument("--instances", required=True,
                    help="comma-separated instance ids, or a path to a file with one id per line")
    ap.add_argument("--model", default="served-model")
    ap.add_argument("--backend", default="openai")
    ap.add_argument("--proxy", required=True, help="OpenAI-compatible base url (-> OPENAI_BASE_URL)")
    ap.add_argument("--api-key", default="local")
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache-cfg", default="vllm")
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--run-id-file", default="results/.current_run_id",
                    help="proxy sidecar — MUST match the path proxy.py reads (its default "
                         "is results/.current_run_id, CWD-relative). Run this script from the "
                         "same CWD as the proxy, or pass an absolute path matching the proxy's.")
    ap.add_argument("--top-n", type=int, default=3)
    ap.add_argument("--context-window", type=int, default=10)
    ap.add_argument("--stage-timeout", type=int, default=600)
    args = ap.parse_args()

    inst_arg = args.instances
    if Path(inst_arg).exists():
        instances = [l.strip() for l in Path(inst_arg).read_text().splitlines() if l.strip()]
    else:
        instances = [s.strip() for s in inst_arg.split(",") if s.strip()]

    adir = Path(args.agentless_dir).resolve()
    # MUST be absolute: the localize/repair stages run with cwd=adir, so a relative
    # --out would make them write under adir/ instead of here (silent empty patches).
    cell = (Path(args.out) / f"agentless__{args.cache_cfg}").resolve()
    cell.mkdir(parents=True, exist_ok=True)
    preds_path = cell / "predictions.jsonl"
    meta_path = cell / "run_meta.jsonl"
    run_id_file = Path(args.run_id_file)
    run_id_file.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if preds_path.exists():
        done = {json.loads(l)["instance_id"] for l in preds_path.read_text().splitlines() if l.strip()}

    base_env = dict(os.environ)
    base_env["OPENAI_BASE_URL"] = args.proxy
    base_env["OPENAI_API_BASE"] = args.proxy
    base_env["OPENAI_API_KEY"] = args.api_key
    base_env["PYTHONPATH"] = f"{adir}:{base_env.get('PYTHONPATH','')}"
    # Agentless clones each repo at base_commit into ./playground (no Docker).

    common = ["--dataset", args.dataset, "--backend", args.backend, "--model", args.model,
              "--num_threads", "1", "--target_id", "__INSTANCE__"]

    for iid in instances:
        if iid in done:
            print(f"[agentless] {iid} already done, skipping", flush=True); continue
        run_id = f"agentless/{iid}/{args.attempt}/{args.cache_cfg}"
        run_id_file.write_text(run_id)            # tag all this instance's LLM traffic
        print(f"[agentless] {iid} ...", flush=True)

        W = cell / "_work" / iid
        W.mkdir(parents=True, exist_ok=True)
        logf = W / "pipeline.log"
        c = [a.replace("__INSTANCE__", iid) for a in common]
        t0 = time.time()
        rcs, timed_out = {}, False
        with logf.open("w") as log_fh:
            # 1. file-level localization (LLM)
            rcs["file"], to = localize(
                ["--file_level", "--output_folder", str(W / "file_level"), "--skip_existing"],
                c, base_env, str(adir), log_fh, args.stage_timeout); timed_out |= to
            # 2. related elements (chained directly off file-level; skip embedding combine)
            rcs["related"], to = localize(
                ["--related_level", "--output_folder", str(W / "related"),
                 "--top_n", str(args.top_n), "--compress", "--compress_assign",
                 "--start_file", str(W / "file_level" / "loc_outputs.jsonl"), "--skip_existing"],
                c, base_env, str(adir), log_fh, args.stage_timeout); timed_out |= to
            # 3. fine-grained edit locations, 1 greedy sample (temp 0)
            rcs["edit"], to = localize(
                ["--fine_grain_line_level", "--output_folder", str(W / "edit_loc"),
                 "--top_n", str(args.top_n), "--compress", "--temperature", "0.0",
                 "--num_samples", "1",
                 "--start_file", str(W / "related" / "loc_outputs.jsonl"), "--skip_existing"],
                c, base_env, str(adir), log_fh, args.stage_timeout); timed_out |= to
            # (no merge stage: --merge only splits MULTIPLE samples into separate
            #  files and expects found_edit_locs as a list-of-sets; with one greedy
            #  sample the edit output is already a {file: [locs]} dict, which is
            #  exactly what repair consumes -- feed it straight in.)
            # 4. repair, 1 greedy diff-format sample
            rcs["repair"], to = run_stage(
                [sys.executable, "agentless/repair/repair.py",
                 "--loc_file", str(W / "edit_loc" / "loc_outputs.jsonl"),
                 "--output_folder", str(W / "repair"),
                 "--loc_interval", "--top_n", str(args.top_n),
                 "--context_window", str(args.context_window),
                 "--max_samples", "1", "--cot", "--diff_format", "--gen_and_process",
                 "--num_threads", "1", "--dataset", args.dataset,
                 "--backend", args.backend, "--model", args.model],
                base_env, str(adir), log_fh, args.stage_timeout); timed_out |= to

        # extract the greedy patch from repair's processed output
        patch = ""
        processed = W / "repair" / "output_0_processed.jsonl"
        if processed.exists():
            for line in processed.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("instance_id") == iid:
                    patch = rec.get("model_patch", "") or ""
                    break

        with preds_path.open("a") as fh:
            fh.write(json.dumps({
                "instance_id": iid,
                "model_name_or_path": f"{args.model}+agentless",
                "model_patch": patch,
            }) + "\n")
        with meta_path.open("a") as fh:
            fh.write(json.dumps({
                "run_id": run_id, "instance_id": iid, "agent": "agentless",
                "cache_cfg": args.cache_cfg, "attempt": args.attempt,
                "wall_clock_s": time.time() - t0, "timed_out": timed_out,
                "returncode": max(rcs.values()) if rcs else -1,
                "stage_returncodes": rcs,
                "patch_nonempty": bool(patch.strip()),
            }) + "\n")
        print(f"[agentless] {iid} done: patch_nonempty={bool(patch.strip())} rcs={rcs}", flush=True)

    print(f"done -> {preds_path}")


if __name__ == "__main__":
    main()
