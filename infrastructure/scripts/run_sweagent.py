#!/usr/bin/env python3
"""SWE-agent 1.x v3 runner — PATTERN-2 (agent brings its own runtime), on the BOX.

SWE-agent is the ACI archetype: purpose-built viewer/search/edit commands driven
through the SWE-ReX runtime. Like openhands, it manages its OWN sandbox container,
so we point that container at THIS task's official era image
(effbench/oh-sweb:<iid>, built on the box) for env-parity with the grading harness
and every other v3 agent.

WHY a standalone runner (not a REGISTRY adapter via base.py's EFFBENCH_IN_IMAGE):
SWE-agent's SWE-ReX spins the container itself. Wrapping it in base.py's own
`docker run era-image ...` would double-containerize. So this runner drives the
host `sweagent run` CLI once per instance (litellm -> the lane proxy -> vLLM) and
lets SWE-ReX own the container. We still honor the harness contract: per-lane
run-id sidecar (proxy per-instance attribution), cell dir
results/sweagent__{cache_cfg}/, predictions.jsonl + run_meta.jsonl, --shard i/k.

★ REPO SOURCE (same gotcha as run_acr.py): the era image's /testbed is an EMPTY
runtime-mount symlink (the repo is bind-mounted at RUN time in the openhands
pattern, NOT baked in). So we do NOT rely on the image's /testbed. Instead we copy
this task's materialized repo from ~/oh_work/{iid} (prep_oh_sweb.sh docker-cp'd it
out of the swebench BASE image -> a real git repo at base_commit) and hand it to
SWE-agent via --env.repo.path=<copy>; SWE-agent uploads that repo into its
container and resets to the base commit. Patch is harvested from SWE-agent's native
<iid>.patch output (the same unified diff that feeds preds.json), so we never need
the container's git state.

RUNS ON THE BOX (needs Docker + effbench/oh-sweb era images + the sweagent venv +
the ~/oh_work materialized workspaces). NOT the pod (pods lack nested docker).

Usage (one lane, on the box):
  /home/ubuntu/sweagent-venv/bin/sweagent --version   # sanity
  /home/ubuntu/sweagent-venv/bin/python scripts/run_sweagent.py \
      --sweagent-bin /home/ubuntu/sweagent-venv/bin/sweagent \
      --instances configs/instances_ext39.txt --shard 0/4 \
      --model served-model \
      --proxy http://localhost:8060/v1 --api-key local \
      --run-id-file results/.swea_run_id_A --cache-cfg qwen_ext39 --out results
"""
import argparse, glob, json, os, subprocess, sys, time
from pathlib import Path


def sh(cmd, **kw):
    return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweagent-bin", default="sweagent",
                    help="the `sweagent` console script (from the sweagent venv)")
    ap.add_argument("--dataset", default="princeton-nlp/SWE-bench_Verified")
    ap.add_argument("--split", default="test")
    ap.add_argument("--instances", required=True, help="comma ids or a file (one id/line)")
    ap.add_argument("--shard", default="", help="i/k -> this lane runs instances where index%k==i")
    ap.add_argument("--model", default="served-model",
                    help="served model name; passed to sweagent as openai/<model>")
    ap.add_argument("--model-temperature", type=float, default=0.0)
    ap.add_argument("--call-limit", type=int, default=200,
                    help="--agent.model.per_instance_call_limit backstop (token budget is "
                         "the real cap, enforced proxy-side via --run-token-budget)")
    ap.add_argument("--proxy", required=True, help="OpenAI-compatible base url (-> --agent.model.api_base)")
    ap.add_argument("--api-key", default="local")
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache-cfg", default="qwen_ext39")
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--run-id-file", default="results/.current_run_id")
    ap.add_argument("--workroot", default=os.path.expanduser("~/oh_work"),
                    help="materialized per-instance repos (prep_oh_sweb.sh) — {workroot}/{iid} is a "
                         "git repo at base_commit; we copy it and pass to --env.repo.path.")
    ap.add_argument("--era-prefix", default="effbench/oh-sweb:",
                    help="deployment image = <era-prefix><iid> (--env.deployment.image)")
    ap.add_argument("--timeout", type=int, default=2400, help="per-instance sweagent wall timeout (s)")
    ap.add_argument("--config", default=os.path.expanduser("~/SWE-agent/config/default.yaml"),
                    help="base SWE-agent ACI config (tool bundles + templates + parse_function). "
                         "`sweagent run` REQUIRES an agent config; default.yaml is the standard ACI.")
    ap.add_argument("--keep-cache-control", action="store_true",
                    help="do NOT strip the anthropic cache_control history processor. By default we "
                         "strip it: it's anthropic-only and breaks litellm's openai/ route to a local "
                         "vLLM model (research-flagged, same reason mini/openhands avoid it).")
    ap.add_argument("--extra", default="",
                    help="extra whitespace-split sweagent flags appended verbatim (tuning hook)")
    args = ap.parse_args()

    # Build the effective config: base ACI config with cache_control stripped (local model).
    eff_config = args.config
    if args.config and not args.keep_cache_control and Path(args.config).exists():
        try:
            import yaml
            cfg = yaml.safe_load(Path(args.config).read_text()) or {}
            agent = cfg.get("agent") if isinstance(cfg, dict) else None
            if isinstance(agent, dict) and agent.get("history_processors"):
                agent["history_processors"] = [
                    p for p in agent["history_processors"]
                    if not (isinstance(p, dict) and p.get("type") == "cache_control")
                ]
                clean = (Path(args.out) / f"sweagent__{args.cache_cfg}").resolve() / "config.clean.yaml"
                clean.parent.mkdir(parents=True, exist_ok=True)
                clean.write_text(yaml.safe_dump(cfg, sort_keys=False))
                eff_config = str(clean)
                print(f"[swea] stripped cache_control -> {eff_config}", flush=True)
        except Exception as e:
            print(f"[swea] WARN could not strip cache_control ({e}); using base config as-is", flush=True)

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

    cell = (Path(args.out) / f"sweagent__{args.cache_cfg}").resolve()
    cell.mkdir(parents=True, exist_ok=True)
    preds_path = cell / "predictions.jsonl"
    meta_path = cell / "run_meta.jsonl"
    run_id_file = Path(args.run_id_file); run_id_file.parent.mkdir(parents=True, exist_ok=True)

    # SWE-agent's replay_config re-validation runs _strip_abspath_from_dict, which treats any
    # config STRING that exists as a path (relative to cwd) as a path and rewrites it. Our repo
    # cwd contains a `docker` entry, so `--env.deployment.type=docker` got mangled to $cwd/docker
    # and the deployment union failed. Run sweagent from an EMPTY neutral dir so bare config
    # words ("docker","never",...) never collide with a real file. (Same class as openhands's
    # run_cwd=/tmp.) All paths we pass are absolute, so cwd is otherwise irrelevant.
    neutral_cwd = cell / "_cwd"
    neutral_cwd.mkdir(parents=True, exist_ok=True)

    done = set()
    if preds_path.exists():
        done = {json.loads(l)["instance_id"] for l in preds_path.read_text().splitlines() if l.strip()}

    # only what we ADD to the env (proxy endpoint + keys); do not leak host secrets.
    base_env = dict(os.environ)
    base = args.proxy.replace("localhost", "127.0.0.1")
    for k_ in ("OPENAI_API_BASE_URL", "OPENAI_API_BASE", "OPENAI_BASE_URL"):
        base_env[k_] = base
    base_env["OPENAI_API_KEY"] = args.api_key
    # local model isn't in litellm's price registry; cost limits are set to 0 (off) on the
    # CLI, but be defensive about any litellm cost lookups too.
    base_env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

    def prepare_repo_copy(iid):
        """v3 repo = the materialized official /testbed for this instance (git repo at
        base_commit). Copy it so SWE-agent's upload/reset never touches the shared
        workspace, and so concurrent lanes don't race on the same dir."""
        src = Path(args.workroot) / iid
        if not (src / ".git").exists():
            raise RuntimeError(f"workspace repo missing/not-git: {src} "
                               f"(run prep_oh_sweb.sh / materialize workspaces)")
        work = cell / "_work" / iid / "repo"
        if work.exists():
            sh(["rm", "-rf", str(work)])
        work.parent.mkdir(parents=True, exist_ok=True)
        sh(["cp", "-a", str(src), str(work)])            # full copy incl .git
        sh(["git", "-C", str(work), "reset", "--hard"])
        sh(["git", "-C", str(work), "clean", "-fd"])
        return work

    def harvest_patch(out_dir, iid):
        """SWE-agent writes <output_dir>/<username>/<exp>/<iid>.patch (single-run) — the
        unified diff that also feeds preds.json. Prefer the id-named file; fall back to
        any *.patch, then to model_patch inside preds.json if present."""
        cands = sorted(glob.glob(os.path.join(str(out_dir), "**", f"{iid}.patch"), recursive=True))
        if not cands:
            cands = sorted(glob.glob(os.path.join(str(out_dir), "**", "*.patch"), recursive=True))
        for p in cands:
            try:
                txt = Path(p).read_text()
            except OSError:
                continue
            if txt.strip():
                return txt, p
        # fallback: preds.json aggregate
        for pj in sorted(glob.glob(os.path.join(str(out_dir), "**", "preds*.json"), recursive=True)):
            try:
                d = json.loads(Path(pj).read_text())
            except Exception:
                continue
            rec = d.get(iid) if isinstance(d, dict) else None
            if isinstance(rec, dict) and (rec.get("model_patch") or "").strip():
                return rec["model_patch"], pj
        return "", (cands[0] if cands else None)

    for iid in instances:
        if iid in done:
            print(f"[swea] {iid} already done, skipping", flush=True); continue
        if iid not in by_id:
            print(f"[swea] {iid} not in dataset, skipping", flush=True); continue
        inst = by_id[iid]
        run_id = f"sweagent/{iid}/{args.attempt}/{args.cache_cfg}"
        run_id_file.write_text(run_id)
        print(f"[swea] {iid} ...", flush=True)

        W = cell / "_work" / iid; W.mkdir(parents=True, exist_ok=True)
        out_dir = W / "swea_out"; out_dir.mkdir(parents=True, exist_ok=True)
        issue_file = W / "problem.md"; issue_file.write_text(inst["problem_statement"] or "")
        logf = W / "swea.log"

        t0 = time.time(); timed_out, rc, patch, patch_path = False, -1, "", None
        try:
            repo = prepare_repo_copy(iid)
            # P6 v1 bindings (both default OFF; baseline runs unchanged):
            #   EFFBENCH_P6_ADDENDUM=<path> - h_prompt policy lines appended
            #   EFFBENCH_REPO_HINTS=1       - h_knowledge repo-derived
            #                                 test-runner hint appended
            _extra = ""
            _ap = os.environ.get("EFFBENCH_P6_ADDENDUM")
            if _ap and os.path.exists(_ap):
                _extra += "\n\n" + open(_ap).read().strip()
            if os.environ.get("EFFBENCH_REPO_HINTS") == "1":
                try:
                    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
                    from agentbench.repo_hints import repo_hint
                    _extra += "\n\n" + repo_hint(str(repo))
                except Exception as _e:
                    print(f"[swea] repo-hint skipped: {_e!r}", flush=True)
            if _extra:
                issue_file.write_text((inst["problem_statement"] or "") + _extra)
            image = f"{args.era_prefix}{iid}"
            cmd = [args.sweagent_bin, "run"]
            if eff_config:
                cmd += [f"--config={eff_config}"]   # base ACI config; CLI overrides below layer on top
            cmd += [f"--agent.model.name=openai/{args.model}",
                   f"--agent.model.api_base={base}",
                   f"--agent.model.api_key={args.api_key}",
                   f"--agent.model.temperature={args.model_temperature}",
                   "--agent.model.per_instance_cost_limit=0",
                   "--agent.model.total_cost_limit=0",
                   f"--agent.model.per_instance_call_limit={args.call_limit}",
                   "--agent.model.max_input_tokens=0",
                   "--env.deployment.type=docker",
                   f"--env.deployment.image={image}",
                   "--env.deployment.pull=never",
                   f"--env.repo.path={repo}",
                   f"--problem_statement.path={issue_file}",
                   f"--output_dir={out_dir}"]
            if args.extra:
                cmd += args.extra.split()
            with logf.open("w") as fh:
                fh.write(f"$ {' '.join(cmd)}\n"); fh.flush()
                try:
                    rc = subprocess.run(cmd, env=base_env, cwd=str(neutral_cwd), stdout=fh,
                                        stderr=subprocess.STDOUT, timeout=args.timeout).returncode
                except subprocess.TimeoutExpired:
                    timed_out, rc = True, 124; fh.write(f"\n[TIMEOUT {args.timeout}s]\n")
            patch, patch_path = harvest_patch(out_dir, iid)
        except Exception as e:
            logf.open("a").write(f"\n[RUNNER ERROR] {e}\n"); rc = -2

        with preds_path.open("a") as fh:
            fh.write(json.dumps({"instance_id": iid,
                                 "model_name_or_path": "served-model+sweagent",
                                 "model_patch": patch}) + "\n")
        with meta_path.open("a") as fh:
            fh.write(json.dumps({"run_id": run_id, "instance_id": iid, "agent": "sweagent",
                                 "cache_cfg": args.cache_cfg, "attempt": args.attempt,
                                 "wall_clock_s": time.time() - t0, "timed_out": timed_out,
                                 "returncode": rc, "patch_nonempty": bool(patch.strip()),
                                 "patch_path": str(patch_path) if patch_path else None}) + "\n")
        # free the per-task repo copy (era checkouts are big); keep swea_out + logs
        sh(["rm", "-rf", str(W / "repo")])
        print(f"[swea] {iid} done: nonempty={bool(patch.strip())} rc={rc}", flush=True)

    print(f"done -> {preds_path}")


if __name__ == "__main__":
    main()
