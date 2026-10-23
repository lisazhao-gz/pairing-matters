"""Concrete adapters for the six agents under comparison.

⚠️ CLI flags drift between versions. Pin versions (configs/versions.lock.md)
and re-verify each adapter against `<agent> --help` for your pinned version.
Each adapter routes the agent to the metering proxy via OpenAI-compatible
env vars / config so all token & latency accounting is centralized.
"""
from __future__ import annotations

import json
import os
import shlex
from pathlib import Path

from .base import AgentAdapter


class AiderAdapter(AgentAdapter):
    """Aider: single-shot headless run. https://aider.chat

    Tuned for a LOCAL OpenAI-compatible coder model. The earlier minimal config
    produced an EMPTY patch (1 LLM call, no edits) because:
      * no edit-format was set, so aider didn't reliably elicit edit blocks from
        an unknown model -> the reply parsed as zero edits;
      * no repo map, so the model had no file context to edit against.
    Fixes below; verify on a real run and adjust per your aider version.
    """
    def command(self, task_prompt: str, workspace: str) -> list[str]:
        # The model tended to ASK which files to add instead of editing (one-shot
        # --message gives it the repo MAP, not file contents). Bigger map + an
        # explicit directive to edit directly pushes it to emit SEARCH/REPLACE.
        directive = ("\n\nIMPORTANT: Make the code changes NOW using aider "
                     "SEARCH/REPLACE edit blocks. Do NOT ask which files to add "
                     "or ask any questions — locate the files from the repo map "
                     "and edit them directly.")
        return [
            self.extra_env.get("AIDER_BIN", "aider"),
            "--model", f"openai/{self.model}",
            "--edit-format", "diff",      # search/replace blocks: robust for coder models
            "--map-tokens", "4096",       # larger repo map -> more file context
            "--yes-always",
            "--no-gitignore",
            "--no-auto-commits",          # patch = `git diff base_commit` over the worktree
            "--no-check-update", "--no-show-model-warnings",
            "--no-detect-urls",           # don't scrape URLs from the issue (unbounded context)
            # NOTE: aider 0.86.2 has no --max-reflections flag (the 3-reflection cap that
            # blocked matplotlib's whitespace-mismatch edits is hardcoded, not tunable here).
            "--message", task_prompt + directive,
        ]


class AiderOperatedAdapter(AgentAdapter):
    """aider with its human-in-the-loop turns supplied by the SAME served model.

    Plain headless aider stalls when the model replies with a plan instead of
    naming files to edit (no human to say "add file X"). This adapter runs
    scripts/aider_operated.py: an "operator" that asks the served model which
    files the issue needs, PRE-ADDS them (`aider --file ...`), then lets aider
    edit — reproducing the human's file-selection step. Fair by construction: the
    operator uses the *served* model, not a stronger one (the LLM stays constant).
    Compare against the plain `aider` cell to see how much steering recovers.
    """
    def command(self, task_prompt: str, workspace: str) -> list[str]:
        task_file = Path(workspace, ".task.txt")
        task_file.write_text(task_prompt)
        wrapper = Path(__file__).resolve().parents[3] / "scripts" / "aider_operated.py"
        py = self.extra_env.get("OPERATOR_PYTHON", "python3")
        return [py, str(wrapper),
                "--model", self.model,
                "--proxy", self.proxy_base,
                "--workspace", workspace,
                "--task-file", str(task_file),
                "--aider-bin", self.extra_env.get("AIDER_BIN", "aider"),
                "--max-files", str(self.extra_env.get("OPERATOR_MAX_FILES", "3"))]


class OpenHandsAdapter(AgentAdapter):
    """OpenHands headless mode. https://github.com/All-Hands-AI/OpenHands

    Pod-specific reality: no docker, so the default docker sandbox runtime won't
    work -> RUNTIME=local (commands run directly on the host). LLM_BASE_URL uses
    127.0.0.1 (not localhost) for the same IPv4/IPv6 reason as OpenCode.

    PIN openhands-ai==1.6.0 (has the `openhands.core.main` headless CLI; 1.8.0 is an
    SDK restructure with no one-shot CLI). VALIDATED fixes (scripts/setup_openhands.sh):
      * RUNTIME=local (no docker). LocalRuntime starts a browser action-server, so it
        needs a Playwright browser: run full `playwright install` (chromium-only MISSES
        chrome-headless-shell) and symlink ~/.cache/playwright -> ~/.cache/ms-playwright
        (OpenHands looks in the former, playwright installs to the latter).
      * Working dir is passed with `-d <workspace>` — NOT SANDBOX_VOLUMES (that's the
        docker-mount format `host:container:mode` and rejects a bare path).
    """
    def env(self) -> dict:
        e = super().env()
        base = self.proxy_base.replace("localhost", "127.0.0.1")
        e.update({
            "LLM_MODEL": f"openai/{self.model}",
            "LLM_BASE_URL": base,
            "LLM_API_KEY": self.api_key,
            "RUNTIME": self.extra_env.get("RUNTIME", "local"),  # no docker here
            # devstral_oh_v1 2026-08-28: OH's default sandbox.timeout=120s is a
            # STARTUP KILLER under multi-lane load — _init_bash_commands times
            # out, an assert in action_execution_server crashes the server
            # (exit 252), and the episode records zero LLM calls. 7/39 episodes
            # died this way. 300s gives init commands room; the runner's
            # fast-crash retry is the second line of defense.
            "SANDBOX_TIMEOUT": self.extra_env.get("SANDBOX_TIMEOUT", "300"),
            # P6 r_env (EFFBENCH_OH_PATH_FIX=1, default off): make plain
            # `python`/`pytest` in the OH bash SESSION resolve testbed-first.
            # The oh-sweb images have the right PATH in their Config.Env, but
            # OH's action server starts sessions with its own PATH — the
            # recurring-import failure class (glm: 12754/15916/13109; devstral:
            # 3 pytest-path cases). Mechanism = OH sandbox startup env vars;
            # VERIFY at preflight (in-container config load) before enabling.
            **({"SANDBOX_RUNTIME_STARTUP_ENV_VARS":
                '{"PATH": "/opt/testbed-bin:/opt/miniconda3/envs/testbed/bin:'
                '/opt/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:'
                '/usr/bin:/sbin:/bin"}'}
               if os.environ.get("EFFBENCH_OH_PATH_FIX") == "1" else {}),
            # belt-and-suspenders with the setup symlink: make playwright look where
            # the browsers actually are, so LocalRuntime's browser server launches.
            "PLAYWRIGHT_BROWSERS_PATH": self.extra_env.get(
                "PLAYWRIGHT_BROWSERS_PATH", os.path.expanduser("~/.cache/ms-playwright")),
        })
        return e

    def run(self, task_prompt: str, workspace: str):
        # DockerRuntime bind-mounts WORKSPACE_BASE (default = cwd/workspace/local) into the
        # sandbox, NOT the -d path. Point it at the actual repo workspace so the agent's
        # edits land in the exact dir the runner harvests `git diff` from. Must be a HOST
        # path (docker-out-of-docker) — it is, via the runner --workdir + host bind-mount.
        if os.environ.get("EFFBENCH_OH_SWEB") == "1":
            # Per-instance combined sandbox image (swebench env + openhands runtime) whose
            # /testbed is symlinked to the mounted /workspace -> the agent's fixes are
            # actually testable, so it stops reverting them. Built by scripts/prep_oh_sweb.sh.
            inst = os.path.basename(workspace.rstrip("/"))
            self.extra_env["SANDBOX_RUNTIME_CONTAINER_IMAGE"] = f"effbench/oh-sweb:{inst}"
        self.extra_env["WORKSPACE_BASE"] = workspace
        return super().run(task_prompt, workspace)

    def run_cwd(self, workspace: str) -> str:
        # NOT the workspace. OpenHands receives the repo via -d/WORKSPACE_BASE, but running
        # WITH cwd=<repo> puts the repo on sys.path[0], so a repo that shadows a package
        # OpenHands itself imports breaks it: psf/requests's own requests/ shadowed the real
        # requests lib -> ImportError 4s in, empty patch (2026-07-13). Run from a neutral dir.
        return "/tmp"

    def command(self, task_prompt: str, workspace: str) -> list[str]:
        py = self.extra_env.get("OPENHANDS_PYTHON", "python")
        module = self.extra_env.get("OPENHANDS_MODULE", "openhands.core.main")
        maxiter = str(self.extra_env.get("OPENHANDS_MAX_ITER", "40"))
        # Same "commit the edit, then finish" nudge that helped the others — OpenHands
        # tends to explore without calling `finish`/landing an edit on a raw issue.
        directive = ("\n\nYou have a real, writable checkout and working tools. Read the "
                     "relevant files, then EDIT the source with str_replace_editor to "
                     "implement the fix, and call finish when the change is made. Do not "
                     "only explore or describe — make the actual code change.")
        # -d sets the working dir (the cloned repo); -i caps agent iterations.
        return [py, "-m", module, "-d", workspace, "-i", maxiter, "-t", task_prompt + directive]


class OpenCodeAdapter(AgentAdapter):
    """OpenCode non-interactive run. https://opencode.ai

    Writes an opencode.json into the workspace pointing the openai provider
    at the proxy, then runs `opencode run`.
    """
    def _write_config(self, workspace: str) -> None:
        # A CUSTOM provider id ("local") with npm @ai-sdk/openai-compatible — NOT
        # the built-in "openai" id, which expects the real OpenAI API and raises
        # ProviderModelNotFoundError for a local model. And 127.0.0.1, not
        # localhost: opencode's node/bun client resolves localhost->IPv6 ::1 and
        # can't reach the IPv4 proxy ("Cannot connect to API"). (Diagnosed live.)
        base = self.proxy_base.replace("localhost", "127.0.0.1")
        cfg = {
            "$schema": "https://opencode.ai/config.json",
            "autoupdate": False,
            "provider": {
                "local": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "local",
                    "options": {"baseURL": base, "apiKey": self.api_key},
                    "models": {self.model: {"name": self.model}},
                }
            },
        }
        blob = json.dumps(cfg, indent=2)
        Path(workspace, "opencode.json").write_text(blob)
        # CRITICAL: opencode 1.17.x reliably loads the GLOBAL config but does NOT
        # reliably load the workspace/project opencode.json from a fresh git
        # checkout -> the workspace-only config gave ProviderModelNotFoundError
        # ("local/served-model" undefined). Writing the SAME provider to the global
        # path fixes it. proxy_base is rewritten each run, so the global config
        # always points at the current proxy (fine: agents run one at a time).
        gdir = Path.home() / ".config" / "opencode"
        gdir.mkdir(parents=True, exist_ok=True)
        (gdir / "opencode.json").write_text(blob)

    def command(self, task_prompt: str, workspace: str) -> list[str]:
        self._write_config(workspace)
        # ROOT CAUSE of empty patches (diagnosed from its trajectory): the model
        # said "Since I cannot access the actual astropy code, I'll simulate the fix"
        # — it did NOT realize it had real file/tool access, so it burned its whole
        # budget writing a "conceptual" fix and ran out just as it began reading real
        # files. The directive must (1) assert it HAS a real checkout + working tools
        # in the CWD, (2) tell it to START by exploring, (3) edit real files, never
        # simulate. (goose succeeds because it runs `tree`/`cat` from step 1.)
        directive = ("\n\nYou ARE in a real, writable checkout of this repository in the "
                     "current working directory, with working tools (read/list/grep/edit). "
                     "START by listing and reading the actual files to find the cause — do "
                     "NOT assume you lack access and do NOT write a 'conceptual' or "
                     "'simulated' fix. Then EDIT the real source file(s) with your edit tool "
                     "to implement the fix. Make the actual code change now.")
        # -m <provider>/<model> is required; the model lives under the custom
        # "local" provider defined in opencode.json above.
        # --dir <workspace>: opencode 1.17.x does NOT use the process cwd as its project
        # root -> it ran in a different dir, the model reported "this appears to be a
        # different repository" and never found the checkout -> empty patch in ~39s.
        # Point it explicitly at the cloned repo. --auto auto-approves permissions so
        # edit/bash don't prompt in headless mode. (opencode 1.18.x renamed the old
        # --dangerously-skip-permissions flag to --auto; verified via `opencode run --help`.)
        return ["opencode", "run", "--dir", workspace,
                "--auto",
                "-m", f"local/{self.model}", task_prompt + directive]


class MiniSweAgentAdapter(AgentAdapter):
    """mini-swe-agent (SWE-agent/mini-swe-agent) — the official successor to SWE-agent.
    VALIDATED on Qwen3-Coder-Next: bash/text-based (no tool-call schema), runs in the
    LOCAL environment (no Docker — fits RunPod), edits the checkout directly. Produced a
    correct flask patch where openhands (tool-schema) could not.

    Config learned the hard way:
      * litellm model id must be `openai/<served>`; api_base/key via OPENAI_API_BASE/KEY.
      * MSWEA_COST_TRACKING=ignore_errors — local model isn't in litellm's price registry
        (otherwise it RuntimeErrors before running).
      * MSWEA_MODEL_NAME + MSWEA_CONFIGURED=true skip the first-run interactive wizard.
      * Do NOT pass `-c <override>` alone — it REPLACES the default config (-> missing
        required fields). Use bare flags: -m, -y (yolo), -l 0 (no cost limit).
      * Runs in cwd (the runner sets cwd=workspace); `mini` edits files there directly.
      * NOTE: long runs can exceed a 32k context; raise vLLM --max-model-len for headroom.
    """
    def env(self) -> dict:
        e = super().env()
        base = self.proxy_base.replace("localhost", "127.0.0.1")
        e.update({
            "OPENAI_API_BASE": base, "OPENAI_BASE_URL": base, "OPENAI_API_KEY": self.api_key,
            "MSWEA_COST_TRACKING": "ignore_errors",
            "MSWEA_MODEL_NAME": f"openai/{self.model}",
            "MSWEA_CONFIGURED": "true",
        })
        return e

    def command(self, task_prompt: str, workspace: str) -> list[str]:
        mini = self.extra_env.get("MINI_BIN", "mini")
        # CAP STEPS: the default mini.yaml has step_limit:0 (unlimited). At a 32k context
        # the window cut mini off after the edit had landed; at 131072 nothing stops it and
        # it runs away (287+ calls, never converging on Qwen). Pass the default config file
        # AND the override (`-c mini.yaml -c agent.step_limit=N`) — passing only the override
        # drops the default config and ValidationErrors. The runner extracts the git diff
        # regardless of the LimitsExceeded exit, so a bound just caps runtime.
        #
        # --exit-immediately (added 2026-07-10, see docs/MINI_SWE_BEHAVIOR.md): mini's default
        # finish path prompts a human ("Agent wants to finish. Type new task or Enter…");
        # headless stdin=DEVNULL -> EOFError -> Abort. That ceremony failed in 100% of Phase-A
        # runs that reached it — 23/50 still resolved only because the harness harvests
        # `git diff` exit-path-independently, and 6 empties were agents whose post-verify
        # git-hygiene (checkout/stash) emptied the tree in the abort window. This flag makes
        # the submit path actually complete (rc=0, Exit: Submitted).
        step_limit = self.extra_env.get("MINI_STEP_LIMIT", "60")
        return [mini, "-m", f"openai/{self.model}", "-y", "--exit-immediately", "-l", "0",
                "-c", "mini.yaml", "-c", f"agent.step_limit={step_limit}", "-t", task_prompt]


class OpenCodeOperatedAdapter(OpenCodeAdapter):
    """opencode + served-model localization operator (same pattern that took aider
    1/8 -> 6/8). Plain opencode edits real files fine on a CONCRETE task but, given
    a raw issue, self-diagnoses and runs out before committing. scripts/
    opencode_operated.py asks the served model which file(s) to edit, then hands
    opencode a concrete file-named "edit now" instruction. Fair: same served model.
    Still writes the provider config (reused from OpenCodeAdapter._write_config)."""
    def command(self, task_prompt: str, workspace: str) -> list[str]:
        self._write_config(workspace)
        task_file = Path(workspace, ".task.txt")
        task_file.write_text(task_prompt)
        wrapper = Path(__file__).resolve().parents[3] / "scripts" / "opencode_operated.py"
        py = self.extra_env.get("OPERATOR_PYTHON", "python3")
        return [py, str(wrapper),
                "--model", self.model,
                "--proxy", self.proxy_base.replace("localhost", "127.0.0.1"),
                "--workspace", workspace,
                "--task-file", str(task_file),
                "--max-files", str(self.extra_env.get("OPERATOR_MAX_FILES", "3"))]


class GooseAdapter(AgentAdapter):
    """Goose headless run. https://github.com/block/goose

    VALIDATED against a local OpenAI-compatible endpoint (CPU pod + mock): Goose's
    `openai` provider streams to /v1/chat/completions — a clean fit for the
    metering proxy + shim (unlike Codex CLI and Cline's `clite`, which now require
    the OpenAI *Responses* API /v1/responses and so can't be metered here).

    Provider wiring: Goose's openai provider builds the URL from OPENAI_HOST (root,
    no path) + OPENAI_BASE_PATH (default `v1/chat/completions`). Our proxy_base is
    `http://host:port/v1`, so we strip the trailing `/v1` for OPENAI_HOST and set
    OPENAI_BASE_PATH explicitly. GOOSE_MODE=auto auto-approves tool calls (headless).
    """
    def env(self) -> dict:
        e = super().env()
        base = self.proxy_base.replace("localhost", "127.0.0.1")
        host = base[:-3] if base.endswith("/v1") else base.rsplit("/v1", 1)[0]
        e.update({
            "GOOSE_PROVIDER": "openai",
            "GOOSE_MODEL": self.model,
            "GOOSE_MODE": "auto",          # auto-approve tool calls (no TTY prompts)
            "OPENAI_HOST": host.rstrip("/"),
            "OPENAI_BASE_PATH": "v1/chat/completions",
            "OPENAI_API_KEY": self.api_key,
        })
        return e

    def command(self, task_prompt: str, workspace: str) -> list[str]:
        # --no-session: one-shot, don't persist a resumable session.
        return [self.extra_env.get("GOOSE_BIN", "goose"), "run", "--no-session", "-t", task_prompt]


class ClineAdapter(AgentAdapter):
    """Cline headless CLI — the `cline` package (binary `cline`, v3.0.29+).

    VALIDATED meterable: unlike the old experimental `@cline/cli`/`clite` 0.0.13
    (which hit the OpenAI Responses API `/v1/responses`), the current `cline` CLI's
    `openai` provider resolves to **openai-compatible** and POSTs to
    `/v1/chat/completions` with a custom base URL — so it meters cleanly through
    our proxy. Runs headless in the workspace (act mode + auto-approve), edits files
    in place (runner extracts the git diff), and emits structured `--json` events.

    The base URL is set via `cline auth` (persisted in --data-dir), NOT a run flag,
    so we auth then run against a workspace-local data dir (hermetic per instance).
    Set CLINE_BIN in configs/agents/cline.yaml if `cline` isn't on the login PATH.
    """
    def command(self, task_prompt: str, workspace: str) -> list[str]:
        cline = self.extra_env.get("CLINE_BIN", "cline")
        data_dir = str(Path(workspace) / ".clinedata")
        directive = ("\n\nYou are in a checked-out repo at the current directory. "
                     "Read the actual source files, find the cause, and EDIT the real "
                     "files to implement the fix now. Do not ask questions; finish autonomously.")
        auth = [cline, "auth", "--provider", "openai", "--baseurl", self.proxy_base,
                "--apikey", self.api_key, "--modelid", self.model, "--data-dir", data_dir]
        run = [cline, "--provider", "openai", "--model", self.model, "--data-dir", data_dir,
               "--cwd", workspace, "--auto-approve", "true", "--json", "--retries", "8",
               task_prompt + directive]
        # cline's shebang is `env node`; on a fresh pod node lives at /workspace/node/bin
        # (the /usr/local/bin symlink is ephemeral and vanishes on restart), so prepend
        # node's dir to PATH. NODE_BIN_DIR overrides; else derive from CLINE_BIN's dir.
        node_dir = self.extra_env.get("NODE_BIN_DIR") or (str(Path(cline).parent) if "/" in cline else "")
        prefix = f'export PATH="{node_dir}:$PATH"; ' if node_dir else ""
        # auth (config) then run; --data-dir keeps each instance's state isolated.
        return ["bash", "-lc", prefix + shlex.join(auth) + " >/dev/null 2>&1 ; " + shlex.join(run)]


class GeminiCLIAdapter(AgentAdapter):
    """Gemini CLI pointed at an OpenAI-compatible endpoint.

    Gemini CLI is built for the Gemini API; support for custom/OpenAI-compatible
    endpoints depends on version (env like OPENAI_BASE_URL / GOOGLE_GEMINI_BASE_URL
    or settings.json modelProvider). If your pinned version cannot target the
    local proxy, EXCLUDE it and note why — otherwise the comparison is unfair.
    """
    def env(self) -> dict:
        e = super().env()
        e.update({
            "GEMINI_API_KEY": self.api_key,
            # version-dependent; verify:
            "GOOGLE_GEMINI_BASE_URL": self.proxy_base,
        })
        return e

    def command(self, task_prompt: str, workspace: str) -> list[str]:
        return ["gemini", "--yolo", "--prompt", task_prompt]


class CodexAdapter(AgentAdapter):
    """OpenAI Codex CLI (`codex`, the Rust CLI) in non-interactive `codex exec` mode.

    ⚠️ METERING GOTCHA — the reason codex was previously EXCLUDED (see run_all.sh /
    FULL_REPORT.md): codex defaults to the OpenAI **Responses API** (`/v1/responses`),
    which our proxy does NOT meter (it logs only /v1/chat/completions + /v1/completions)
    and vLLM only serves experimentally. FIX: pin `wire_api = "chat"` in the provider
    config below so codex POSTs to /v1/chat/completions — metered cleanly, same as
    opencode/goose. This is what makes codex admissible to the constant-LLM comparison.

    Wiring (mirrors OpenCodeAdapter): write a hermetic per-workspace config under
    CODEX_HOME=<workspace>/.codex with a custom `local` model_provider pointing at the
    proxy (127.0.0.1, not localhost — same IPv4 reason as opencode/goose), then run
    `codex exec` headless with sandbox+approvals bypassed so it edits files without TTY
    prompts. The runner extracts `git diff` afterwards.

    ⚠️ VERSION-SENSITIVE — verify against the installed codex before trusting a run:
      * `codex exec --help` for the exact subcommand + flags (`--cd`, `--sandbox`,
        `--skip-git-repo-check`, `--dangerously-bypass-approvals-and-sandbox`).
      * that `[model_providers.local]` still takes `base_url` / `env_key` / `wire_api`.
      * gate 1 instance and CONFIRM the proxy logs codex's calls (if requests.jsonl
        stays flat, codex is on /v1/responses -> wire_api pin didn't take -> unmetered).
    """
    def _codex_home(self, workspace: str) -> Path:
        # A stable home OUTSIDE any workspace AND outside /tmp: codex refuses to create its
        # helper binaries under /tmp ("Refusing to create helper binaries under temporary
        # dir"), and anything under the workspace would pollute `git diff`. Runs are serial,
        # so one shared home is fine (config is rewritten each run).
        return Path(self.extra_env.get("CODEX_HOME") or (Path.home() / ".codex-bench"))

    def env(self) -> dict:
        e = super().env()
        ws = getattr(self, "_ws", None)
        e["CODEX_HOME"] = str(self._codex_home(ws)) if ws else e.get("CODEX_HOME", os.path.expanduser("~/.codex"))
        e["OPENAI_API_KEY"] = self.api_key   # referenced by env_key in config.toml
        # codex's npm launcher is `#!/usr/bin/env node`, so node must be on PATH. CODEX_BIN's
        # dir (e.g. /workspace/node/bin) holds both `codex` and `node` — prepend it (else rc=127
        # "node: No such file or directory" and codex never runs -> unmetered).
        cbin = self.extra_env.get("CODEX_BIN")
        if cbin and "/" in cbin:
            e["PATH"] = str(Path(cbin).parent) + ":" + e.get("PATH", "")
        return e

    def _write_config(self, workspace: str) -> None:
        base = self.proxy_base.replace("localhost", "127.0.0.1")
        home = self._codex_home(workspace)
        home.mkdir(parents=True, exist_ok=True)
        cfg = (
            f'model = "{self.model}"\n'
            f'model_provider = "local"\n'
            f'approval_policy = "never"\n'
            f'sandbox_mode = "danger-full-access"\n'
            f'[model_providers.local]\n'
            f'name = "local"\n'
            f'base_url = "{base}"\n'
            f'env_key = "OPENAI_API_KEY"\n'
            f'wire_api = "responses"\n'  # codex >=~0.14 DROPPED chat; only Responses API. The proxy
                                         # now meters /v1/responses (maps input/output_tokens+cached).
        )
        (home / "config.toml").write_text(cfg)

    def command(self, task_prompt: str, workspace: str) -> list[str]:
        self._ws = workspace           # so env() can locate CODEX_HOME
        self._write_config(workspace)
        directive = ("\n\nYou ARE in a real, writable checkout of this repository at the "
                     "current directory, with working tools. Read the actual files to find "
                     "the cause, then EDIT the real source to implement the fix now. Do not "
                     "only describe or simulate — make the actual code change.")
        codex = self.extra_env.get("CODEX_BIN", "codex")
        # `codex exec` = non-interactive automation mode. Bypass sandbox+approvals so it
        # can edit/run headlessly (workspace is already isolated per instance).
        return [codex, "exec", "--skip-git-repo-check",
                "--dangerously-bypass-approvals-and-sandbox",
                "--cd", workspace, task_prompt + directive]


class HermesAdapter(AgentAdapter):
    """Template adapter — fill in for whichever 'Hermes' agent you mean.

    Set cmd via configs/agents/hermes.yaml: `command_template` with {prompt}.
    """
    command_template: list[str] | None = None

    def command(self, task_prompt: str, workspace: str) -> list[str]:
        tpl = self.extra_env.pop("_command_template", None) or self.command_template
        if not tpl:
            raise NotImplementedError("Configure hermes command_template in configs/agents/hermes.yaml")
        return [part.replace("{prompt}", task_prompt) for part in tpl]


REGISTRY = {
    "aider": AiderAdapter,
    "aider-operated": AiderOperatedAdapter,
    "openhands": OpenHandsAdapter,
    "opencode": OpenCodeAdapter,
    "opencode-operated": OpenCodeOperatedAdapter,
    "mini-swe-agent": MiniSweAgentAdapter,
    "goose": GooseAdapter,
    "cline": ClineAdapter,
    "gemini-cli": GeminiCLIAdapter,
    "codex": CodexAdapter,
    "hermes": HermesAdapter,
}
