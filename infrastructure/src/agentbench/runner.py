"""Run one agent over SWE-bench instances and collect patches + timing.

For each instance:
  1. clone repo at base_commit into an isolated workspace
  2. write run_id to the proxy's run-id file (tags all LLM traffic)
  3. invoke the agent headlessly with the standard prompt template
  4. extract `git diff base_commit` as the model_patch
  5. append to predictions.jsonl (official SWE-bench format)

Grading is done separately by agentbench.evaluate (official harness), so
accuracy is leaderboard-comparable.
"""
from __future__ import annotations

import argparse
import json
import os
import py_compile
import re as _re
import shutil
import threading
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path

import yaml
from datasets import load_dataset

from .agents.adapters import REGISTRY

PROMPT_TEMPLATE_PATH = Path(__file__).resolve().parents[2] / "configs" / "prompt_template.txt"


def sh(cmd: list[str], cwd: str | None = None, check: bool = True) -> subprocess.CompletedProcess:
    # errors="replace": a `git diff` can contain non-UTF-8 bytes when the agent touches
    # a file with latin-1/binary content (psf__requests-2931 crashed the whole 25-instance
    # sweep on byte 0xe1 with the default strict text=True). Lenient decode keeps one bad
    # instance from killing the run; the affected patch gets U+FFFD in place of bad bytes.
    return subprocess.run(cmd, cwd=cwd, check=check, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")


_CACHE_LOCK = threading.Lock()


def _fix_ownership(ws: Path) -> None:
    # In-image (v3) episodes run as root inside the container, so agent edits
    # and .git writes land root-owned on the host -> the runner's own git
    # (ubuntu) fails with rc 128 at harvest ("git add -A" on the smoke run).
    # Reclaim the tree before any host-side git operation. sudo -n: the bench
    # box has passwordless sudo; elsewhere this no-ops harmlessly.
    if os.environ.get("EFFBENCH_IN_IMAGE"):
        sh(["sudo", "-n", "chown", "-R", f"{os.getuid()}:{os.getgid()}", str(ws)],
           check=False)


def _hide_history(ws: Path) -> None:
    # EFFBENCH_HIDE_HISTORY=1 (harness v2): remove every ref except a work
    # branch at the current checkout, so `git log --all`/`git branch -a` cannot
    # reveal post-base commits (the future-peek leak found 2026-07-26: ~34% of
    # solved runs consulted history; 2 solves copied the future fix verbatim).
    # Objects may remain reachable via a shared cache, but without refs the
    # future is undiscoverable by normal git commands. Applied to BOTH the
    # clone path and the materialized era workspaces (OH_SWEB / v3).
    if os.environ.get("EFFBENCH_HIDE_HISTORY") != "1":
        return
    sh(["git", "checkout", "-B", "work"], cwd=str(ws))
    sh(["git", "remote", "remove", "origin"], cwd=str(ws), check=False)
    refs = subprocess.run(["git", "for-each-ref", "--format=%(refname)",
                           "refs/heads", "refs/tags", "refs/remotes"],
                          cwd=str(ws), capture_output=True, text=True).stdout.split()
    for ref in refs:
        if ref != "refs/heads/work":
            sh(["git", "update-ref", "-d", ref], cwd=str(ws), check=False)
    sh(["git", "reflog", "expire", "--expire=all", "--all"], cwd=str(ws), check=False)


def prepare_workspace(instance: dict, root: Path) -> Path:
    repo = instance["repo"]                       # e.g. "django/django"
    base_commit = instance["base_commit"]
    ws = root / instance["instance_id"]
    if os.environ.get("EFFBENCH_OH_SWEB") == "1":
        # openhands-sweb: the workspace is the pre-materialized swebench *installed* repo
        # (scripts/prep_oh_sweb.sh docker-cp'd /testbed here). Do NOT clone — a fresh clone
        # has no deps installed, so the model can't verify fixes and reverts them (the
        # Docker-era ~0/25 failure). Reset prior-attempt edits but KEEP untracked build
        # artifacts (.so) that compiled repos need. The combined image effbench/oh-sweb:<iid>
        # symlinks /testbed->/workspace so the editable install resolves to this mount;
        # harvest diffs against the SWE-bench env-setup baseline commit (NOT base_commit:
        # for sphinx/astropy images the env commit edits tracked files, and those hunks
        # in the patch trigger reverse-apply at eval — see extract_patch._diff_base).
        if not (ws / ".git").exists():
            raise RuntimeError(f"OH_SWEB workspace not materialized: {ws} "
                               f"(run scripts/prep_oh_sweb.sh first)")
        _fix_ownership(ws)  # prior in-image episode may have left root-owned files
        # Reset to the PRISTINE materialized baseline, not HEAD: agents that
        # COMMIT their edits move HEAD, and reset --hard HEAD then preserves the
        # previous episode's work into the next one (caught live: smoke-2's
        # patch contained smoke-1's commit). The swebench images stamp their
        # env-setup commit with the literal subject "SWE-bench" — that commit
        # is the true baseline tree; fall back to HEAD if absent.
        baseline = sh(["git", "rev-list", "--max-count=1", "--grep=^SWE-bench$",
                       "HEAD"], cwd=str(ws), check=False).stdout.strip() or "HEAD"
        sh(["git", "reset", "--hard", baseline], cwd=str(ws), check=False)
        _hide_history(ws)   # v3: era workspaces must not leak post-base refs either
        sh(["chmod", "o+rwx", str(root)], check=False)
        sh(["chmod", "-R", "o+rwX", str(ws)], check=False)
        return ws
    if ws.exists():
        shutil.rmtree(ws)
    # Cache location is overridable so it can persist across sweeps (each mkdtemp
    # ws_root starts empty -> every sweep re-cloned every repo, a large share of the
    # inter-task GPU-idle gap). Keep it on LOCAL disk: network-volume git is slow.
    cache_root = Path(os.environ.get("EFFBENCH_REPO_CACHE") or (root / "_repos"))
    cache = cache_root / repo.replace("/", "__")
    with _CACHE_LOCK:  # prefetch thread may race the main thread on first clone
        if not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            sh(["git", "clone", f"https://github.com/{repo}.git", str(cache)])
    sh(["git", "clone", "--shared", str(cache), str(ws)])
    sh(["git", "checkout", "-f", base_commit], cwd=str(ws))
    sh(["git", "clean", "-fdx"], cwd=str(ws))
    _hide_history(ws)
    # openhands runs its action-execution server as a NON-root user (uid 1000); the
    # runner's tempdir workspace is root:0700, and the agent's cwd IS this dir, so
    # without this the server can't operate here and LocalRuntime never becomes
    # alive (RetryError -> empty patch). Make the tree traversable + writable for
    # that user. Harmless for the other agents (single-tenant benchmark box).
    sh(["chmod", "o+rwx", str(root)], check=False)
    sh(["chmod", "-R", "o+rwX", str(ws)], check=False)
    # openhands DockerRuntime mounts ONLY the workspace into its sandbox, NOT the shared
    # _repos cache that `git clone --shared` points to via .git/objects/info/alternates.
    # -> git is broken in the sandbox ("bad object HEAD"), openhands' edits never net a
    # diffable change, and the harvest comes back empty. De-reference the alternates so the
    # clone is SELF-CONTAINED. Env-gated: only openhands pays the repack cost (~seconds).
    if os.environ.get("EFFBENCH_UNSHARE_REPO") == "1":
        sh(["git", "repack", "-a", "-d"], cwd=str(ws), check=False)
        alt = ws / ".git" / "objects" / "info" / "alternates"
        try:
            alt.unlink()
        except FileNotFoundError:
            pass
    return ws


def extract_patch(ws: Path, base_commit: str) -> str:
    # Diff of everything the agent did (committed or not) vs the base commit,
    # EXCLUDING agent scaffolding artifacts that agents drop in the workspace
    # (e.g. aider's .aider.chat.history.md / .aider.input.history, opencode.json).
    # Without these excludes the "patch" is polluted with the agent's own logs and
    # the official grader sees a bogus diff. Exclude via git pathspecs.
    def _diff_base() -> str:
        # OH_SWEB (in-image) workspaces: the official swebench image stamps its
        # env-setup edits (pyproject/setup.py pins, tox.ini) as a commit with
        # subject "SWE-bench" ON TOP of base_commit. Diffing against base_commit
        # leaks those hunks into the patch; at eval time they are already applied,
        # `git apply` fails, and the grader's GNU `patch` fallback reverse-applies
        # the WHOLE diff ("Assuming -R") — the agent's fix is silently graded as
        # absent (11 GLM v3 runs graded on base code, 2026-07-27). Diff against
        # the same baseline prepare_workspace resets to.
        if os.environ.get("EFFBENCH_OH_SWEB") == "1":
            b = sh(["git", "rev-list", "--max-count=1", "--grep=^SWE-bench$",
                    "HEAD"], cwd=str(ws), check=False).stdout.strip()
            if b:
                return b
        return base_commit

    def _diff() -> str:
        _fix_ownership(ws)
        sh(["git", "add", "-A"], cwd=str(ws))
        diff_base = _diff_base()
        excludes = [":(exclude).aider*", ":(exclude)**/.aider*",
                    ":(exclude)opencode.json", ":(exclude).opencode*",
                    ":(exclude).gemini*", ":(exclude).cline*",
                    ":(exclude).task.txt"]  # operator (aider-operated) scratch
        # Drop NEW binary files (agent scratch: test_output.png etc.). A binary
        # in the diff makes `git apply` non-atomic at eval and can trigger the
        # same reverse-apply failure; no gold patch adds binaries.
        num = sh(["git", "diff", "--numstat", diff_base, "--", ".", *excludes],
                 cwd=str(ws), check=False).stdout
        for line in num.splitlines():
            parts = line.split("\t")
            if len(parts) == 3 and parts[0] == "-" and parts[1] == "-":
                p = parts[2]
                if "=>" in p:  # rename syntax; leave untouched
                    continue
                in_base = sh(["git", "cat-file", "-e", f"{diff_base}:{p}"],
                             cwd=str(ws), check=False).returncode == 0
                if not in_base:
                    excludes.append(f":(exclude){p}")
                    print(f"  [harvest] dropping new binary file from patch: {p}", flush=True)
        out = sh(["git", "diff", "--no-color", diff_base, "--", ".", *excludes],
                 cwd=str(ws), check=False)
        return out.stdout

    patch = _diff()
    if not patch.strip():
        # STASH HARVEST ("stash-and-die", mini-Qwen django-15103): the model had a
        # working fix, ran `git stash` to test the pre-change baseline, then crashed
        # (context overflow) before popping — the fix was sitting in the stash while
        # `git diff` returned empty. If the tree is clean but a stash exists, pop it
        # and take that diff instead of discarding a potentially graded patch.
        stashes = sh(["git", "stash", "list"], cwd=str(ws), check=False).stdout
        if stashes.strip():
            sh(["git", "stash", "pop"], cwd=str(ws), check=False)
            patch = _diff()
            if patch.strip():
                print("  [harvest] empty tree but non-empty stash -> recovered patch from git stash", flush=True)
    # P6 r_harvest corruption gate (EFFBENCH_HARVEST_GUARD=1, default off).
    # glm_mini_v1 django-13109: a wedged episode left the workspace git state
    # damaged and the diff-vs-baseline came out as 603KB/300+ files (docs,
    # CSS, .eslintrc) — a corrupted harvest, not a model patch. Ceiling:
    # if the patch touches an implausible number of files/bytes, retry the
    # ALTERNATE diff base (base_commit vs the SWE-bench-stamped commit),
    # keep the smaller result, and mark the harvest CORRUPT-SUSPECT in the
    # sweep log when even that is over the ceiling.
    if os.environ.get("EFFBENCH_HARVEST_GUARD") == "1" and patch.strip():
        def _measure(p):
            return sum(1 for ln in p.splitlines() if ln.startswith("+++ ")), len(p)
        nfiles, nbytes = _measure(patch)
        if nfiles > 25 or nbytes > 150_000:
            alt = sh(["git", "diff", "--no-color", base_commit, "--", "."],
                     cwd=str(ws), check=False).stdout
            af, ab = _measure(alt) if alt.strip() else (10**9, 10**9)
            if (af, ab) < (nfiles, nbytes):
                print(f"  [harvest-guard] ceiling breach ({nfiles} files/{nbytes}B) -> "
                      f"alternate base smaller ({af} files/{ab}B), using it", flush=True)
                patch, (nfiles, nbytes) = alt, (af, ab)
            if nfiles > 25 or nbytes > 150_000:
                # ENFORCE, don't just log (devstral_oh_v1 django-14787: a 35.8MB
                # corrupted diff was recorded with only a log line and graded as
                # a model failure). A patch this size is never a model patch;
                # record empty so the failure is honest and retryable.
                print(f"  [harvest-guard] CORRUPT harvest REJECTED: {nfiles} files, "
                      f"{nbytes} bytes after best-base retry — recording empty patch", flush=True)
                return ""
    return patch


def build_prompt(instance: dict, ws: str | None = None) -> str:
    # Paper-6 v1 serving condition, both default OFF (baseline runs unchanged):
    #   EFFBENCH_PROMPT_TEMPLATE — alternate template path (M3 policy lines).
    #   EFFBENCH_REPO_HINTS=1    — append the machine-derived test-runner hint
    #                              (M2, agentbench/repo_hints.py); needs ws.
    tpl_path = os.environ.get("EFFBENCH_PROMPT_TEMPLATE") or PROMPT_TEMPLATE_PATH
    tpl = Path(tpl_path).read_text()
    prompt = tpl.format(problem_statement=instance["problem_statement"], repo=instance["repo"])
    if ws and os.environ.get("EFFBENCH_REPO_HINTS") == "1":
        from agentbench.repo_hints import repo_hint
        prompt += "\n\n" + repo_hint(ws)
    return prompt


def load_agent(name: str, cfg_dir: Path, proxy: str, timeout_s: int):
    cls = REGISTRY[name]
    cfg_path = cfg_dir / f"{name}.yaml"
    cfg = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else {}
    extra_env = cfg.get("env", {})
    if "command_template" in cfg:
        extra_env["_command_template"] = cfg["command_template"]
    return cls(
        name=name,
        proxy_base=proxy,
        model=cfg.get("model", "served-model"),
        extra_env=extra_env,
        # CLI --timeout is a HARD cap (min wins): a per-agent yaml timeout_s can't
        # exceed it, so --timeout reliably bounds per-instance wall-clock and one
        # pathological case (e.g. aider's repo-map scan on a huge repo) can't hang the run.
        timeout_s=min(cfg.get("timeout_s", timeout_s), timeout_s),
    )


# ---------------------------------------------------------------------------
# Paper-3 mechanical guards (EFFBENCH_GUARD=1). Verify-before-accept + ONE
# mechanical retry. Design constraints (from the governor result): triggers are
# DETERMINISTIC checks, the retry is a FRESH episode carrying concrete failure
# evidence — never mid-episode prompt psychology. Public tests only (never the
# hidden FAIL_TO_PASS set), so there is no oracle leakage. Guards change the
# pairing definition: guarded cells must be labeled (cache_cfg) and compared
# against unguarded baselines, never mixed.

def _guard_cmd(ws: Path, inner: list[str]) -> list[str]:
    # v3 in-image mode: the era deps exist ONLY inside the official per-instance
    # image, so the guard's compile/test checks must run there too — a host-side
    # `python3 -m pytest` would ImportError and grade every check "env-blocked",
    # silently disarming the guard. Mirrors base.py's in-image config (wrong-door
    # PATH, PYTHONPATH=/workspace for the /testbed<->/workspace dual-spelling,
    # HOME outside the mount). Host mode: returns `inner` unchanged.
    tpl = os.environ.get("EFFBENCH_IN_IMAGE", "")
    if not tpl:
        # host mode: bare `python` may not exist (Ubuntu ships python3 only)
        return (["python3"] + inner[1:]) if inner and inner[0] == "python" else inner
    iid = ws.name
    path = ("/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:"
            "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
    ns = os.environ.get("EFFBENCH_CONTAINER_NS", "")
    return ["docker", "run", "--rm", "--name", f"effbench_guard_{ns}{iid}",
            "-v", f"{ws}:/workspace", "-w", "/workspace",
            "-e", "HOME=/tmp", "-e", f"PATH={path}", "-e", "PYTHONPATH=/workspace",
            tpl.format(iid=iid)] + inner


def _guard_container_cleanup(ws: Path) -> None:
    # subprocess timeout kills only the docker CLIENT; remove the container too.
    if os.environ.get("EFFBENCH_IN_IMAGE"):
        ns = os.environ.get("EFFBENCH_CONTAINER_NS", "")
        subprocess.run(["docker", "rm", "-f", f"effbench_guard_{ns}{ws.name}"],
                       capture_output=True)


def _verify_patch(ws: Path, patch: str) -> dict:
    g = {"empty": False, "binaries": False, "compile_errors": [], "tests": "skipped",
         "tests_detail": "", "pytest_cache_evidence": (ws / ".pytest_cache").exists(),
         "trigger": False, "summary": ""}
    if not patch.strip():
        g.update(empty=True, trigger=True, summary="zero-edit: no changes in the repository")
        return g
    if "\nBinary files " in patch or patch.startswith("Binary files "):
        g["binaries"] = True
    touched = [f for f in _re.findall(r"^\+\+\+ b/(.+)$", patch, _re.M) if f != "/dev/null"]
    py = [f for f in touched if f.endswith(".py") and (ws / f).exists()]
    if py and os.environ.get("EFFBENCH_IN_IMAGE"):
        # compile with the ERA python (host python may accept syntax the era
        # interpreter rejects, and vice versa); one batch call, attribute by name.
        try:
            r = subprocess.run(_guard_cmd(ws, ["python", "-m", "py_compile", *py]),
                               capture_output=True, text=True, errors="replace",
                               timeout=120)
            if r.returncode != 0:
                err = (r.stderr or r.stdout or "").strip()
                hit = [f for f in py if f in err] or [py[0]]
                g["compile_errors"].append(f"{'; '.join(hit)}: {err[:200]}")
        except subprocess.TimeoutExpired:
            _guard_container_cleanup(ws)
    else:
        for f in py:
            try:
                py_compile.compile(str(ws / f), doraise=True)
            except Exception as e:
                g["compile_errors"].append(f"{f}: {str(e)[:200]}")
    if os.environ.get("EFFBENCH_VERIFY_TESTS", "1") == "1" and py and not g["compile_errors"]:
        targets = []
        for f in py[:4]:
            stem = Path(f).stem
            for pat in (f"test_{stem}*.py", f"test*{stem}*.py"):
                for hit in list((ws).rglob(pat))[:2]:
                    p = str(hit.relative_to(ws))
                    if "venv" not in p and p not in targets:
                        targets.append(p)
            if len(targets) >= 4:
                break
        if not targets:
            g["tests"] = "no-tests-found"
        else:
            try:
                r = subprocess.run(_guard_cmd(ws, ["python", "-m", "pytest", "-x", "-q",
                                                   *targets[:4]]),
                                   cwd=str(ws), capture_output=True, text=True,
                                   errors="replace", timeout=300)
                out = (r.stdout or "") + (r.stderr or "")
                if r.returncode == 0:
                    g["tests"] = "pass"
                elif r.returncode == 5:
                    g["tests"] = "no-tests-collected"
                elif "No module named pytest" in out:
                    g["tests"] = "env-blocked"   # runner host lacks pytest; not a patch problem
                elif "ModuleNotFoundError" in out or "ImportError" in out:
                    stems = {Path(f).stem for f in py}
                    broke_touched = any(s in l for l in out.splitlines()
                                        for s in stems
                                        if "Error" in l or "error" in l)
                    g["tests"] = "fail" if broke_touched else "env-blocked"
                elif r.returncode == 1:
                    g["tests"] = "fail"
                else:
                    g["tests"] = "env-blocked"
                g["tests_detail"] = out[-1200:]
            except subprocess.TimeoutExpired:
                g["tests"] = "env-blocked-timeout"
                _guard_container_cleanup(ws)
    g["trigger"] = bool(g["empty"] or g["binaries"] or g["compile_errors"] or g["tests"] == "fail")
    bits = []
    if g["empty"]: bits.append("empty patch")
    if g["binaries"]: bits.append("binary files in diff")
    if g["compile_errors"]: bits.append(f"{len(g['compile_errors'])} file(s) fail to compile")
    if g["tests"] == "fail": bits.append("nearby public tests FAIL")
    g["summary"] = "; ".join(bits) or f"ok (tests: {g['tests']})"
    return g


def _guard_report(g: dict) -> str:
    lines = ["", "", "[AUTOMATED VERIFICATION REPORT — a mechanical check of your previous attempt found problems:]"]
    if g["empty"]:
        lines.append("- You made NO changes to the repository. The task requires editing source files.")
    if g["binaries"]:
        lines.append("- Your diff contains BINARY files (e.g. images). Delete them from the repository; only source-code changes belong in the diff.")
    for e in g["compile_errors"]:
        lines.append(f"- Syntax/compile error introduced by your edit: {e}")
    if g["tests"] == "fail":
        lines.append("- The repository's own tests near your changed files FAIL:")
        lines.append("  " + (g.get("tests_detail") or "")[-800:].replace("\n", "\n  "))
    lines.append("Fix these problems in the SAME working directory (your previous edits are still there). "
                 "Run the repository's real test suite for the code you change before finishing.")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", required=True, choices=sorted(REGISTRY))
    p.add_argument("--dataset", default="princeton-nlp/SWE-bench_Verified")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--instances", default=None,
                   help="Explicit instance set — a file (one instance_id/line) or comma-separated "
                        "list. Selects exactly these, in the given order. Use the SAME set across "
                        "agents for an apple-to-apple comparison (e.g. a diverse cross-repo set from "
                        "scripts/select_queries.py). Takes precedence over --limit.")
    p.add_argument("--shard", default=None,
                   help="i/k — process only instances where (index %% k == i). Lets K runners "
                        "split the SAME --limit set across K parallel processes (each with its own "
                        "--proxy port + --run-id-file) to fill the otherwise-idle GPU. Use distinct "
                        "--out per shard and merge after, since shards of one agent would otherwise "
                        "append to the same predictions.jsonl concurrently.")
    p.add_argument("--attempt", type=int, default=1, help="seed/attempt index for variance runs")
    # Study 2 (reasoning toggle): the mode and cap are enforced MECHANICALLY at
    # the proxy (--force-sampling injects chat_template_kwargs.enable_thinking
    # and max_tokens); these flags only RECORD the condition into run_meta so
    # every row is attributable (a prior cell shipped with empty agent_version
    # — the condition must never be implicit in the cache_cfg label alone).
    p.add_argument("--mode", default="",
                   help="reasoning-mode label for run_meta, e.g. think / nothink")
    p.add_argument("--output-cap", type=int, default=None,
                   help="per-request max_tokens enforced at the proxy, recorded in run_meta")
    p.add_argument("--cache-cfg", default="default",
                   help="label for the serving/KV-cache config under test (e.g. nocache, "
                        "vllm, lmcache). Tags run_id and the output dir so B-vs-C comparisons "
                        "don't overwrite each other. The actual KV behaviour is set when you "
                        "launch vLLM; this is just the bookkeeping label.")
    p.add_argument("--proxy", default="http://localhost:8010/v1")
    p.add_argument("--run-id-file", default="results/.current_run_id")
    p.add_argument("--out", default="results")
    p.add_argument("--workdir", default=None)
    p.add_argument("--timeout", type=int, default=1800)
    args = p.parse_args()

    ds = load_dataset(args.dataset, split=args.split)
    if args.instances:
        import os as _os
        if _os.path.exists(args.instances):
            wanted = [l.strip() for l in Path(args.instances).read_text().splitlines() if l.strip()]
        else:
            wanted = [s.strip() for s in args.instances.split(",") if s.strip()]
        idx_by_id = {ds[i]["instance_id"]: i for i in range(len(ds))}
        sel = [idx_by_id[w] for w in wanted if w in idx_by_id]   # preserve wanted order
        missing = [w for w in wanted if w not in idx_by_id]
        if missing:
            print(f"WARNING: {len(missing)} requested instance_ids not in dataset: {missing[:3]}...")
        ds = ds.select(sel)
    elif args.limit:
        ds = ds.select(range(args.limit))
    if args.shard:
        si, sk = (int(x) for x in args.shard.split("/"))
        ds = ds.select([j for j in range(len(ds)) if j % sk == si])

    # One output "cell" per (agent, cache_cfg) so each serving config is graded
    # and analyzed separately. analyze.py reads agent/cache_cfg back out of run_meta.
    cell = f"{args.agent}__{args.cache_cfg}"
    out_dir = Path(args.out) / cell
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / "predictions.jsonl"
    meta_path = out_dir / "run_meta.jsonl"
    ws_root = Path(args.workdir or tempfile.mkdtemp(prefix="effbench_"))
    cfg_dir = Path(__file__).resolve().parents[2] / "configs" / "agents"
    agent = load_agent(args.agent, cfg_dir, args.proxy, args.timeout)

    # P5 (docs/MINI_SWE_BEHAVIOR.md / HARNESS_ENGINEERING_PRINCIPLES): record the agent
    # binary's version once so every run_meta row is attributable to an exact CLI version.
    agent_version = ""
    ver_bins = {"mini-swe-agent": "MINI_BIN", "goose": "GOOSE_BIN", "aider": "AIDER_BIN",
                "aider-operated": "AIDER_BIN", "cline": "CLINE_BIN", "codex": "CODEX_BIN"}
    vb = agent.extra_env.get(ver_bins.get(args.agent, ""), "")
    if not vb:
        # Agents invoked straight off PATH have no *_BIN env — probe by name
        # (P5: empty agent_version shipped once already; never again).
        vb = {"opencode": "opencode"}.get(args.agent, "")
    if vb:
        try:
            import subprocess as _sp
            agent_version = _sp.run([vb, "--version"], capture_output=True, text=True,
                                    timeout=30).stdout.strip()[:120]
        except Exception:
            pass

    done = set()
    if preds_path.exists():
        done = {json.loads(l)["instance_id"] for l in preds_path.read_text().splitlines() if l.strip()}

    pending = [i for i in ds if i["instance_id"] not in done]
    # Workspace PREFETCH: prepare instance N+1's checkout while instance N's agent
    # runs, so the GPU-idle inter-task gap shrinks to container start + harvest.
    # Disabled for OH_SWEB (workspaces are pre-materialized, prep is cheap).
    prefetcher = None if os.environ.get("EFFBENCH_OH_SWEB") == "1" else ThreadPoolExecutor(max_workers=1)
    prefetch: dict = {}

    def _prefetch(idx: int) -> None:
        if prefetcher is not None and idx < len(pending):
            nxt = pending[idx]
            prefetch[nxt["instance_id"]] = prefetcher.submit(prepare_workspace, nxt, ws_root)

    _prefetch(0)
    for pos, instance in enumerate(pending):
        iid = instance["instance_id"]
        run_id = f"{args.agent}/{iid}/{args.attempt}/{args.cache_cfg}"
        Path(args.run_id_file).parent.mkdir(parents=True, exist_ok=True)
        Path(args.run_id_file).write_text(run_id)

        print(f"[{args.agent}] {iid} ...", flush=True)
        t_setup = time.time()
        fut = prefetch.pop(iid, None)
        try:
            ws = fut.result() if fut is not None else prepare_workspace(instance, ws_root)
        except Exception as e:
            print(f"  [warn] prefetched workspace failed ({e!r}) — preparing inline", flush=True)
            ws = prepare_workspace(instance, ws_root)
        setup_s = time.time() - t_setup
        _prefetch(pos + 1)  # overlap the NEXT prep with this instance's agent run
        t0 = time.time()
        prompt = build_prompt(instance, str(ws))
        # P5: capture the exact command (prompt-bearing args elided to keep meta small).
        try:
            agent_cmd = " ".join(a if len(a) <= 200 else "<PROMPT>" for a in agent.command(prompt, str(ws)))
        except Exception:
            agent_cmd = ""
        result = agent.run(prompt, str(ws))
        # FAST-CRASH RETRY (openhands django-14053: agent died at startup with ZERO
        # LLM calls -> empty patch scored as a model failure). Signature: nonzero rc
        # + finished far too fast to have worked. Retry in a fresh workspace.
        # devstral_oh_v1 (2026-08-28): the OH DockerRuntime boot-death takes ~128s
        # (runtime init timeout, "Connection reset by peer", zero LLM calls) and
        # sailed past the 45s window — 7/39 episodes recorded as model failures.
        # Window and retry count are env-tunable; defaults preserve old behavior.
        _fc_window = int(os.environ.get("EFFBENCH_FAST_CRASH_WINDOW", "45"))
        _fc_retries = int(os.environ.get("EFFBENCH_FAST_CRASH_RETRIES", "1"))
        _fc_used = 0
        while (result.returncode not in (0, None) and not result.timed_out
                and result.wall_clock_s < _fc_window and _fc_used < _fc_retries):
            _fc_used += 1
            print(f"  [retry] fast crash (rc={result.returncode}, "
                  f"{result.wall_clock_s:.0f}s) — retry {_fc_used}/{_fc_retries}", flush=True)
            if os.environ.get("EFFBENCH_OH_SWEB") != "1":
                shutil.rmtree(ws, ignore_errors=True)  # OH_SWEB ws is materialized, not re-clonable
            ws = prepare_workspace(instance, ws_root)
            result = agent.run(build_prompt(instance, str(ws)), str(ws))
        # Surface the agent's own output when it fails — without this an agent crash is
        # invisible (only rc/wall land in run_meta), which cost hours debugging openhands.
        if result.returncode not in (0, None):
            print(f"  [agent rc={result.returncode}] output tail:\n"
                  f"{(result.stdout_tail or '')[-2500:]}", flush=True)
        # Belt-and-suspenders: a single instance's patch extraction must never kill the
        # whole sweep (one non-UTF-8 diff already crashed a 25-instance run). Record an
        # empty patch and move on if extraction throws for any reason.
        t_ex = time.time()
        try:
            patch = extract_patch(ws, instance["base_commit"])
        except Exception as e:
            print(f"  [warn] extract_patch failed for {iid}: {e!r} — recording empty patch", flush=True)
            patch = ""
        extract_s = time.time() - t_ex

        # Paper-3 guards: verify-before-accept + one mechanical retry (fresh
        # episode, same workspace, concrete evidence). Off unless EFFBENCH_GUARD=1.
        guard = guard2 = None
        guard_retried = False
        if os.environ.get("EFFBENCH_GUARD") == "1" and not result.timed_out:
            guard = _verify_patch(ws, patch)
            if guard["trigger"]:
                guard_retried = True
                # EFFBENCH_GUARD_BLIND=1: Run-3 fair baseline — retry fires on the
                # same trigger but WITHOUT the verification report (plain fresh
                # attempt, same budget). Guard-with-evidence must beat this.
                blind = os.environ.get("EFFBENCH_GUARD_BLIND") == "1"
                print(f"  [guard] {guard['summary']} -> one {'BLIND' if blind else 'mechanical'} retry", flush=True)
                result = agent.run(build_prompt(instance, str(ws)) + ("" if blind else _guard_report(guard)), str(ws))
                try:
                    patch = extract_patch(ws, instance["base_commit"])
                except Exception as e:
                    print(f"  [warn] extract_patch failed post-retry: {e!r}", flush=True)
                    patch = ""
                guard2 = _verify_patch(ws, patch)
                print(f"  [guard] post-retry: {guard2['summary']}", flush=True)

        with preds_path.open("a") as fh:
            fh.write(json.dumps({
                "instance_id": iid,
                "model_name_or_path": f"{agent.model}+{args.agent}",
                "model_patch": patch,
            }) + "\n")
        with meta_path.open("a") as fh:
            fh.write(json.dumps({
                "run_id": run_id, "instance_id": iid, "agent": args.agent,
                "cache_cfg": args.cache_cfg,
                "mode": args.mode, "output_cap": args.output_cap,
                # P5: exact CLI version + invocation, so every row is attributable
                # (CLI flags drift fast; see docs/MINI_SWE_BEHAVIOR.md).
                "agent_version": agent_version, "agent_command": agent_cmd,
                "attempt": args.attempt, "wall_clock_s": time.time() - t0,
                # Tier-1 gap instrumentation: setup_s ~0 when the prefetch finished
                # in time; large values = clone/copy dominated the inter-task gap.
                "setup_s": round(setup_s, 2), "extract_s": round(extract_s, 2),
                "prefetched": fut is not None,
                # Paper-3 guard record: verdicts of the mechanical verify pass
                # (None when EFFBENCH_GUARD is off). wall_clock_s spans BOTH
                # episodes when guard_retried is true.
                "guard": guard, "guard_retried": guard_retried, "guard_after_retry": guard2,
                "guard_blind": os.environ.get("EFFBENCH_GUARD_BLIND") == "1",
                "timed_out": result.timed_out, "returncode": result.returncode,
                "patch_nonempty": bool(patch.strip()),
                # tail of the agent's own output — invaluable for diagnosing empty
                # patches (did the model produce edits? did the CLI error?).
                "stdout_tail": (result.stdout_tail or "")[-2000:],
            }) + "\n")
        if os.environ.get("EFFBENCH_OH_SWEB") != "1":
            shutil.rmtree(ws, ignore_errors=True)  # keep OH_SWEB materialized ws (not re-clonable)

    if prefetcher is not None:
        prefetcher.shutdown(wait=False, cancel_futures=True)
    print(f"done -> {preds_path}")

    # --- P0 controller retry drain (paper-4 pilot) --------------------------
    # The proxy's S-stage appends aborted instances (as agent/instance/cfg) to
    # the retry queue. At cell end, give each ONE fresh episode: remove the
    # aborted attempt's rows and re-invoke this runner for those instances with
    # --attempt 2. The proxy keys the token budget by (agent, instance, cfg) in
    # controller mode, so attempt 2 spends only the task's REMAINING budget.
    # EFFBENCH_NO_DRAIN guards against recursion.
    qpath = Path(os.environ.get("EFFBENCH_RETRY_QUEUE", "results/.control/retry_queue"))
    if os.environ.get("EFFBENCH_NO_DRAIN") != "1" and qpath.exists():
        mine = []
        for line in qpath.read_text().splitlines():
            parts = line.strip().split("/")
            if len(parts) == 3 and parts[0] == args.agent and parts[2] == args.cache_cfg:
                mine.append(parts[1])
        mine = sorted(set(mine))
        if mine:
            print(f"[drain] {len(mine)} aborted instance(s) queued for a fresh episode: "
                  f"{' '.join(mine)}", flush=True)
            for fname in ("predictions.jsonl", "run_meta.jsonl"):
                fp = preds_path.parent / fname
                if fp.exists():
                    kept = [l for l in fp.read_text().splitlines()
                            if l.strip() and json.loads(l).get("instance_id") not in mine]
                    fp.write_text("\n".join(kept) + ("\n" if kept else ""))
            # consume the drained entries so a crash-loop can't replay them forever
            rest = [l for l in qpath.read_text().splitlines() if l.strip()
                    and l.strip() not in {f"{args.agent}/{i}/{args.cache_cfg}" for i in mine}]
            qpath.write_text("\n".join(rest) + ("\n" if rest else ""))
            import subprocess as _sp
            import sys as _sys
            cmd = [_sys.executable, "-m", "agentbench.runner",
                   "--agent", args.agent, "--dataset", args.dataset, "--split", args.split,
                   "--instances", ",".join(mine), "--attempt", "2",
                   "--cache-cfg", args.cache_cfg, "--out", args.out,
                   "--proxy", args.proxy, "--run-id-file", args.run_id_file,
                   "--timeout", str(args.timeout)]
            if args.workdir:
                cmd += ["--workdir", args.workdir]
            if args.mode:
                cmd += ["--mode", args.mode]
            if args.output_cap:
                cmd += ["--output-cap", str(args.output_cap)]
            env = dict(os.environ, EFFBENCH_NO_DRAIN="1")
            print(f"[drain] re-invoking: {' '.join(cmd)}", flush=True)
            _sp.run(cmd, env=env)


if __name__ == "__main__":
    main()
