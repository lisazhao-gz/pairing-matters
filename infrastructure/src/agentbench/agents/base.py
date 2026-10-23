"""Agent adapters: each agent is a headless CLI invocation in a workspace.

Contract: given (workspace, task_prompt, env), run to completion within budget;
the runner extracts `git diff` afterwards. Adapters must NOT measure tokens —
the proxy does that.
"""
from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass, field


@dataclass
class AgentResult:
    returncode: int
    timed_out: bool
    stdout_tail: str
    wall_clock_s: float = 0.0


@dataclass
class AgentAdapter:
    name: str
    proxy_base: str          # e.g. http://localhost:8010/v1
    model: str               # served model name in vLLM
    api_key: str = "local-dummy-key"
    extra_env: dict = field(default_factory=dict)
    timeout_s: int = 1800

    def env(self) -> dict:
        e = os.environ.copy()
        e.update({
            # Most OpenAI-compatible CLIs respect one of these:
            "OPENAI_API_BASE": self.proxy_base,
            "OPENAI_BASE_URL": self.proxy_base,
            "OPENAI_API_KEY": self.api_key,
        })
        e.update(self.extra_env)
        return e

    def command(self, task_prompt: str, workspace: str) -> list[str]:
        raise NotImplementedError

    def run_cwd(self, workspace: str) -> str:
        """Working dir for the agent process. Defaults to the workspace; an adapter can
        override it when running *inside* the repo breaks the agent (see OpenHands)."""
        return workspace

    # ---- Harness v3: per-instance era-image execution ---------------------
    # EFFBENCH_IN_IMAGE="effbench/oh-sweb:{iid}" makes run() execute the agent
    # INSIDE the official SWE-bench per-instance image for the task (era python,
    # deps compiled), instead of on the bare host. Design decisions:
    #   * the workspace dir is mounted at /workspace; the oh-sweb images symlink
    #     /testbed -> /workspace, so editable installs resolve to the mount and
    #     the harvest on the host side stays `git diff base_commit` unchanged.
    #   * WRONG-DOOR RULE (v3 plan rule 5): PATH inside the container leads with
    #     the testbed conda env, so the model's plain `python`/`pip`/`pytest`
    #     hit the era environment, never an empty system python.
    #   * --network host: the agent reaches the metering proxy on 127.0.0.1.
    #   * only env vars the ADAPTER set (delta vs the host env) are forwarded —
    #     the host environ is not leaked into the container.
    #   * EFFBENCH_AGENT_BIN_DIR (host dir holding the agent binary, e.g.
    #     /opt/agents/bin with `opencode`) is mounted read-only and prepended
    #     to PATH after the testbed env.
    def _in_image(self, cmd: list[str], workspace: str) -> tuple[list[str], str | None]:
        tpl = os.environ.get("EFFBENCH_IN_IMAGE", "")
        if not tpl:
            return cmd, None
        ws = workspace.rstrip("/")
        iid = os.path.basename(ws)
        image = tpl.format(iid=iid)
        # EFFBENCH_CONTAINER_NS: namespace prefix (e.g. "p1_") so two parallel
        # lanes (paper-1 + paper-2 sweeps on one box) can run the SAME instance
        # without docker-name collisions. Empty = legacy single-lane names.
        ns = os.environ.get("EFFBENCH_CONTAINER_NS", "")
        cname = f"effbench_agent_{ns}{iid}"
        mapped = [a.replace(ws, "/workspace") for a in cmd]
        cwd = self.run_cwd(workspace).replace(ws, "/workspace")
        path = ("/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:/opt/agents/bin:"
                "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
        docker_cmd = ["docker", "run", "--rm", "--name", cname, "--network", "host",
                      "-v", f"{ws}:/workspace",
                      "-w", cwd,
                      # HOME must be writable but OUTSIDE /workspace, or agent state
                      # dirs would pollute the harvested diff.
                      "-e", "HOME=/tmp",
                      "-e", f"PATH={path}",
                      # The era install's .pth points at /testbed (a symlink to
                      # /workspace in the oh-sweb images), so the same package is
                      # importable under two spellings -> the bare `pytest` script
                      # dies with "Plugin name already registered:
                      # /testbed/.../conftest.py". Pinning the repo first on
                      # PYTHONPATH makes every import resolve to the /workspace
                      # spelling; verified: bare `pytest` then collects cleanly.
                      "-e", "PYTHONPATH=/workspace"]
        bin_dir = os.environ.get("EFFBENCH_AGENT_BIN_DIR", "")
        if bin_dir:
            docker_cmd += ["-v", f"{bin_dir}:/opt/agents/bin:ro"]
        # forward only what the adapter itself set (proxy endpoint, model, keys),
        # with workspace paths remapped.
        for k, v in self.env().items():
            if os.environ.get(k) == v or not isinstance(v, str):
                continue
            docker_cmd += ["-e", f"{k}={v.replace(ws, '/workspace')}"]
        # P6 v2 levers (default off): the in-container agent reads these flags
        # (mini's effbench_p6 module), so forward them when set on the host.
        for k in ("EFFBENCH_PARSE_GUARD", "EFFBENCH_FINISH_GATE"):
            if os.environ.get(k):
                docker_cmd += ["-e", f"{k}={os.environ[k]}"]
        return docker_cmd + [image] + mapped, cname

    def run(self, task_prompt: str, workspace: str) -> AgentResult:
        import time, os, signal
        cmd = self.command(task_prompt, workspace)
        cmd, container = self._in_image(cmd, workspace)
        t0 = time.time()
        # start_new_session=True -> the child is its own process-group leader, so on
        # timeout we can SIGKILL the WHOLE tree. Critical: agents spawn grandchildren
        # (aider-operated -> aider; agents -> pytest) that a plain subprocess timeout
        # would ORPHAN — leaving them running and STILL calling the model concurrently,
        # which breaks the serial guarantee and corrupts per-instance proxy metering.
        proc = subprocess.Popen(
            cmd, cwd=self.run_cwd(workspace), env=self.env(),
            # stdin from /dev/null -> headless: sys.stdin.isatty() is False, so agents take
            # their non-interactive path instead of blocking on input(). Without this, mini's
            # InteractiveAgent prompts "New step limit:" at step_limit (interactive.py:92) and
            # aider blocks on confirmations/auto-run -> the process hangs until the SIGKILL
            # timeout, inflating wall_clock_s to the timeout for every instance.
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            start_new_session=True,
        )
        try:
            out, _ = proc.communicate(timeout=self.timeout_s)
            return AgentResult(proc.returncode, False, (out or "")[-4000:],
                               wall_clock_s=time.time() - t0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)   # kill the whole group
            except ProcessLookupError:
                pass
            # In-image mode: SIGKILL only killed the docker CLIENT — the container
            # (and the agent in it, still calling the model) survives. Remove it
            # explicitly or the serial-metering guarantee breaks.
            if container:
                subprocess.run(["docker", "rm", "-f", container],
                               capture_output=True, timeout=60)
            try:
                out, _ = proc.communicate(timeout=15)
            except Exception:
                out = ""
            return AgentResult(-1, True, (out or "")[-4000:], wall_clock_s=time.time() - t0)

    def pretty_cmd(self, task_prompt: str, workspace: str) -> str:
        return " ".join(shlex.quote(c) for c in self.command(task_prompt, workspace))
