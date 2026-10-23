"""Transparent OpenAI-compatible metering proxy in front of vLLM.

Why: agents self-report usage inconsistently. Routing every agent through this
proxy gives agent-agnostic measurements of tokens, latency, TTFT, #calls, and
vLLM prefix-cache hits. Each logged call (results/requests.jsonl) carries both the
raw `cached_tokens` and the derived `cache_hit_rate` (cached/prompt). With --record,
the trace additionally captures the LLM's responses (assistant content + reasoning +
tool_calls) alongside the agent's requests, so a run is a full conversation, not just
the agent side.

Run:
    python -m agentbench.proxy --upstream http://localhost:8000 --port 8010 \
        --log results/requests.jsonl

Run attribution (see _run_id):
  - Preferred: the `x-run-id` request header. It travels with the request, so
    concurrent clients (scripts/loadgen.py simulating multiple users) each stay
    correctly tagged.
  - Fallback: a sidecar file (--run-id-file) the runner overwrites before each
    instance — for real agent CLIs that can't set headers. This is a singleton,
    so file-tagged runs must be strictly sequential.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn

app = FastAPI()
STATE: dict = {}


def _run_id(request: Request) -> str:
    # Prefer a per-request header: it travels WITH the request, so concurrent
    # clients (e.g. scripts/loadgen.py simulating multiple users) each carry
    # their own identity and stay correctly attributed. The sidecar file is a
    # singleton and only works when one run is active at a time — fine for real
    # agent CLIs that can't set headers, fatal under concurrency.
    hdr = request.headers.get("x-run-id")
    if hdr:
        return hdr.strip() or "untagged"
    f = STATE.get("run_id_file")
    if f and os.path.exists(f):
        try:
            return Path(f).read_text().strip() or "untagged"
        except OSError:
            return "untagged"
    return "untagged"


def _log(record: dict) -> None:
    with open(STATE["log_path"], "a") as fh:
        fh.write(json.dumps(record) + "\n")


def _record(entry: dict) -> None:
    """Append one JSON line to the trace file. Two kinds share the file:
      * kind="request"  — the full body the AGENT sent (messages, tools, params);
        written immediately, before any forced-sampling override, so it survives a
        watchdog SIGKILL and stays replayable by scripts/loadgen.py.
      * kind="response" — the LLM's reply (assistant content + reasoning + tool_calls)
        plus usage and cache_hit_rate; written after the upstream call completes.
    loadgen replays only request entries (it filters on `body`)."""
    with open(STATE["record_path"], "a") as fh:
        fh.write(json.dumps(entry) + "\n")


# --- W2 perseveration watchdog, LOG-ONLY mode (--watchdog-log) -------------------------
# Detects degenerate response loops: the model emitting the same (content + tool-call)
# response repeatedly, including period-2 A-B-A-B oscillations (mpl-23314: 2,295 calls,
# which a lag-1-only detector would MISS). Log-only: it never kills anything — it stamps
# `wd_dup_run` (current consecutive lag<=2 match count) into every metering row and prints
# one loud line when a run first crosses WD_THRESHOLD. Validation basis (retro replay of
# all v3+guard cells): solved runs max 4-8; stuck runs 239-2,295.
WD_THRESHOLD = 20
_WD: dict = {}   # run_id -> {"h": [last, prev], "run": int, "fired": bool}


def _wd_note(run_id: str, content: str, tool_calls) -> int:
    import hashlib
    tc = ""
    for t in (tool_calls or []):
        fn = (t.get("function") or {}) if isinstance(t, dict) else {}
        tc += (fn.get("name") or "") + (fn.get("arguments") or "")
    h = hashlib.md5(((content or "") + "\x00" + tc).encode("utf-8", "replace")).hexdigest()
    st = _WD.setdefault(run_id, {"h": [], "run": 0, "fired": False})
    st["run"] = st["run"] + 1 if h in st["h"] else 0
    st["h"] = ([h] + st["h"])[:2]
    if st["run"] >= WD_THRESHOLD and not st["fired"]:
        st["fired"] = True
        print(f"[watchdog-log] {run_id}: {st['run']} consecutive lag<=2 duplicate responses "
              f"— degenerate loop signature (log-only, no action taken)", flush=True)
    return st["run"]


# --- P0 controller (--controller): rule detectors + M->D->S escalation ladder ----------
# Paper-4 pilot (docs/PAPER4_PILOT_P0_2026-08-06.md). Per-run ladder over the W2
# duplicate counter; thresholds chosen from the V0 replay findings
# (analysis/p4/V0_FINDINGS.md): M/D fires are cheap so they trigger early (6/10);
# an ABORT requires the validated WD_THRESHOLD=20 *and* both cheaper stages having
# already fired — persistence-after-intervention, because V0 showed duplicate
# streaks also occur in runs that go on to solve. Every action -> actions.jsonl.
_CTL: dict = {}   # base_key -> {stage, m_left, d_pending, aborted}

CTL_D_PAYLOAD = (
    "[CONTROLLER NOTICE — automated, mechanical] Your recent responses repeated "
    "the same action without progress. Do not repeat it again. Choose a DIFFERENT "
    "next step: re-read your plan, try a different command, or begin implementing "
    "the fix by editing the source file you identified. If you believe the task is "
    "complete, produce your final answer now."
)


def _ctl_base(run_id: str) -> str:
    # agent/instance/attempt/cfg -> agent/instance/cfg (attempts share one budget
    # and one ladder history; a fresh episode should not reset the abort record,
    # but DOES reset the dup counter since _WD is keyed by full run_id).
    p = (run_id or "").split("/")
    return "/".join(p[:2] + p[3:]) if len(p) >= 4 else run_id


def _ctl_log(base: str, run_id: str, **kw) -> None:
    path = STATE.get("controller_actions") or "results/actions.jsonl"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps({"ts": time.time(), "base": base, "run_id": run_id,
                             "spent_completion_tokens": BUDGET.get(base, 0), **kw}) + "\n")


def _ctl_on_response(run_id: str, dup: int) -> None:
    """Ladder progression, called once per response with the current dup count.
    Ladder state is keyed by the FULL run_id: a fresh retry episode (attempt 2)
    starts with a fresh ladder — only the token budget is shared across
    attempts (via _budget_key/_ctl_base)."""
    if not STATE.get("controller"):
        return
    base = _ctl_base(run_id)
    st = _CTL.setdefault(run_id, {"stage": 0, "m_left": 0, "d_pending": False, "aborted": False})
    if st["aborted"]:
        return
    thr = STATE.get("controller_thresholds") or (6, 10, 20)
    if st["stage"] == 0 and dup >= thr[0]:
        st["stage"] = 1
        st["m_left"] = 2
        _ctl_log(base, run_id, situation="S2", rule=f"dup>={thr[0]}", ladder_stage="M",
                 action="temp_bump", params={"delta": 0.3, "turns": 2}, dup=dup)
    elif st["stage"] == 1 and st["m_left"] == 0 and dup >= thr[1]:
        st["stage"] = 2
        st["d_pending"] = True
        _ctl_log(base, run_id, situation="S2", rule=f"dup>={thr[1]}", ladder_stage="D",
                 action="guidance_pending", dup=dup)
    elif st["stage"] == 2 and not st["d_pending"] and dup >= thr[2]:
        st["stage"] = 3
        st["aborted"] = True
        _ctl_log(base, run_id, situation="S2", rule=f"dup>={thr[2]}", ladder_stage="S",
                 action="abort_episode", dup=dup)
        q = STATE.get("retry_queue") or "results/.control/retry_queue"
        Path(q).parent.mkdir(parents=True, exist_ok=True)
        with open(q, "a") as fh:
            fh.write(base + "\n")


def _ctl_request_hooks(run_id: str, body: dict):
    """Request side: abort gate, M temperature bump, D guidance injection.
    Returns a JSONResponse to short-circuit with, or None to continue."""
    if not STATE.get("controller"):
        return None
    base = _ctl_base(run_id)
    st = _CTL.get(run_id)
    if not st:
        return None
    if st["aborted"]:
        _ctl_log(base, run_id, ladder_stage="S", action="abort_429")
        return JSONResponse(status_code=429, content={"error": {
            "message": "episode aborted by controller (persistent degenerate loop "
                       "after M and D interventions). Episode over.",
            "type": "controller_abort", "code": "controller_abort"}})
    if st["m_left"] > 0:
        st["m_left"] -= 1
        t = body.get("temperature")
        body["temperature"] = min(1.0, (t if isinstance(t, (int, float)) else 0.7) + 0.3)
        _ctl_log(base, run_id, ladder_stage="M", action="temp_bump_applied",
                 params={"temperature": body["temperature"]})
    if st["d_pending"]:
        st["d_pending"] = False
        msgs = body.get("messages")
        if isinstance(msgs, list):
            msgs.append({"role": "user", "content": CTL_D_PAYLOAD})
            _ctl_log(base, run_id, ladder_stage="D", action="guidance_injected")
    return None


def _hit_rate(usage: dict) -> float | None:
    """vLLM prefix-cache hit rate for one call = cached_tokens / prompt_tokens."""
    details = (usage or {}).get("prompt_tokens_details") or {}
    prompt = (usage or {}).get("prompt_tokens")
    cached = details.get("cached_tokens")
    if not prompt or cached is None:
        return None
    return cached / prompt


def _record_response(run_id: str, t0: float, path: str, response: dict | None, usage: dict) -> None:
    """Write the LLM response side of a call to the trace (only if --record is on)."""
    if not STATE.get("record_path"):
        return
    _record({
        "ts": t0, "run_id": run_id, "path": path, "kind": "response",
        "response": response,
        "usage": usage or {},
        "cache_hit_rate": _hit_rate(usage),
    })


_METRIC_PAT = re.compile(r"vllm:prefix_cache_(queries|hits)_total\S*\s+([0-9.e+]+)")


async def _cache_counters() -> tuple[float, float] | None:
    """Read vLLM's prometheus prefix-cache counters (queries, hits). Fallback for
    serving builds whose usage lacks prompt_tokens_details (our source-built
    '0.23.0'): the proxy samples counters before/after each upstream call, and the
    per-call delta IS the per-call cache hit — valid because agent runs are serial
    (one in-flight request). Enabled with --cache-from-metrics."""
    try:
        r = await STATE["client"].get(STATE["upstream"] + "/metrics", timeout=5)
        vals = dict()
        for m in _METRIC_PAT.finditer(r.text):
            vals[m.group(1)] = vals.get(m.group(1), 0.0) + float(m.group(2))
        if "queries" in vals and "hits" in vals:
            return vals["queries"], vals["hits"]
    except Exception:
        pass
    return None


def _metrics_cache_fields(before, after) -> dict:
    if not before or not after:
        return {}
    dq, dh = after[0] - before[0], after[1] - before[1]
    if dq <= 0:
        return {}
    return {"cached_tokens": int(dh), "cache_hit_rate": dh / dq}


def _usage_record(run_id: str, t0: float, ttft: float | None, usage: dict, n_choices: int, path: str) -> dict:
    details = (usage or {}).get("prompt_tokens_details") or {}
    # Reasoning-channel share of the completion (vLLM --reasoning-parser). None
    # when the server exposes no completion_tokens_details — probe VALUES per
    # serving config before trusting it (study-2 toggle-purity check: with
    # thinking off this must be exactly 0, not null).
    cdetails = (usage or {}).get("completion_tokens_details") or {}
    return {
        "run_id": run_id,
        "ts": t0,
        "path": path,
        "latency_s": time.time() - t0,
        "ttft_s": ttft,
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "completion_tokens": (usage or {}).get("completion_tokens"),
        "total_tokens": (usage or {}).get("total_tokens"),
        "reasoning_tokens": cdetails.get("reasoning_tokens"),
        "cached_tokens": details.get("cached_tokens"),
        "cache_hit_rate": _hit_rate(usage),   # cached/prompt per call — KV prefix-cache hit rate
        "n_choices": n_choices,
    }


# ---------------------------------------------------------------------------
# Governor v1 — the "smoke detector" (docs/ADAPTER_LAYER_PLAN.md, calibrated on
# the 25b Qwen dataset, results/analysis/governor_dataset/). Five counters over
# traffic the proxy already sees; NO model calls. Detectors:
#   D1 exact-dup action run >=3           -> ALARM; if hot >=3 of next 10 turns -> QUIT
#   D2 scaffold parse-reject streak >=4   -> (same escalation as D1)
#   D3 call-budget warning at 80% of --governor-call-budget      (warn once)
#   D4 context warning at 85% of --governor-ctx-limit            (warn once)
#   D5 no-edit-by-40-turns nudge          (ALARM-ONLY by design — fires on some
#      healthy long-diagnosis runs, so it must never escalate to QUIT)
# Backtest on 122 episodes: D1/D2 quit fires on 14/36 empties, 0/37 resolved.
# Injections are appended user-turn messages; the scaffold's own history is
# untouched (it never echoes them back), so each injection is one-shot by nature.
GOV: dict = {}
_GOV_REJ = re.compile(r"expected to be one of|Error occurred in processing last action|"
                      r"EXACTLY ONE action|Could not parse|Malformed action", re.I)
_GOV_EDIT = re.compile(r"str_replace_editor.{0,200}(create|str_replace|insert)|sed\s+-i|"
                       r'"name": "(edit|write)|^edit |^write |>\s*\S+\.py|git apply', re.S | re.I)

_GOV_MSG = {
    "alarm": "[SUPERVISOR NOTICE] You appear stuck: your recent actions are repeating "
             "or being rejected by the environment. Briefly state what you have learned "
             "so far, then take a DIFFERENT action. Do not repeat the previous action.",
    "quit":  "[SUPERVISOR DIRECTIVE] Stop exploring now. If you have made code edits, "
             "finalize them immediately. If not, give a clear final conclusion: "
             "(1) the root cause you identified, (2) why you could not complete a fix, "
             "(3) the most promising next step. Then end the session via your normal "
             "completion action (finish/submit), or reply in plain text with no action.",
    "budget": "[SUPERVISOR NOTICE] You are approaching your step budget. If you have a "
              "fix in mind, APPLY the edit now and finalize — prefer completing a "
              "minimal fix over further exploration.",
    "ctx":   "[SUPERVISOR NOTICE] The conversation context is nearly full. Avoid "
             "commands with large outputs and finalize your changes NOW.",
    "noedit": "[SUPERVISOR NOTICE] You have made no code edit after many turns of "
              "investigation. If you have enough understanding, attempt the fix now.",
}


def _gov_state(rid: str) -> dict:
    if rid not in GOV and len(GOV) > 64:   # runs are serial; keep the table tiny
        GOV.clear()
    return GOV.setdefault(rid, dict(
        calls=0, last_act=None, dup_run=1, rej_streak=0, edits=0,
        alarmed=False, post_alarm_turns=0, hot_after_alarm=0, quit_sent=False,
        last_prompt_tokens=0, warned=set(), pending=[]))


def _gov_action_repr(message: dict | None) -> str:
    m = message or {}
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function", {})
        return (fn.get("name", "") + " " + (fn.get("arguments") or "")).strip()
    return (m.get("content") or "").strip()


def _governor_post(rid: str, message: dict | None, usage: dict) -> None:
    """Response side: update action counters, decide pending injections."""
    st = _gov_state(rid)
    act = _gov_action_repr(message)
    st["dup_run"] = st["dup_run"] + 1 if (act and act == st["last_act"]) else 1
    st["last_act"] = act
    if _GOV_EDIT.search(act or ""):
        st["edits"] += 1
    st["last_prompt_tokens"] = (usage or {}).get("prompt_tokens") or st["last_prompt_tokens"]
    hot = st["dup_run"] >= 3 or st["rej_streak"] >= 4
    if not st["alarmed"]:
        if hot:
            st["alarmed"] = True
            st["pending"].append("alarm")
    elif not st["quit_sent"]:
        st["post_alarm_turns"] += 1
        if hot:
            st["hot_after_alarm"] += 1
        if st["hot_after_alarm"] >= 3 and st["post_alarm_turns"] <= 10:
            st["quit_sent"] = True
            st["pending"].append("quit")
        elif st["post_alarm_turns"] > 10 and st["hot_after_alarm"] < 3:
            st["alarmed"] = False          # recovered — re-arm the alarm
            st["post_alarm_turns"] = 0
            st["hot_after_alarm"] = 0
    else:
        # PERSISTENT QUIT (v1.1): a single quit directive is demonstrably ignored
        # (live run 2026-07-07: all governed openhands-Qwen episodes sailed past a
        # one-shot quit to the 100-cap). While the run STAYS hot after quit_sent,
        # re-inject the directive every turn, up to a cap — sustained pressure
        # instead of a note that sinks into history.
        if hot and st.get("quit_reinjects", 0) < 8:
            st["quit_reinjects"] = st.get("quit_reinjects", 0) + 1
            st["pending"].append("quit")


def _normalize_request(rid: str, body: dict, mode: str) -> None:
    """Transport-layer request fixups for scaffold<->model interface bugs.
    `mode` is a comma-set of: `content` (assistant content null->""),
    `toolchoice` (set tool_choice=auto when tools present and unset),
    `maxtokens` (set max_tokens default when unset). Mutates body in place;
    logs a one-line summary of what it touched so the effect is auditable.
    The trace already recorded the ORIGINAL body before this runs."""
    modes = {m.strip() for m in mode.split(",") if m.strip()}
    touched = {"content_nulls": 0, "tool_choice": False, "max_tokens": False}
    if "content" in modes:
        for m in body.get("messages") or []:
            if m.get("role") == "assistant" and m.get("content") is None:
                m["content"] = ""
                touched["content_nulls"] += 1
    if "toolchoice" in modes and body.get("tools") and "tool_choice" not in body:
        body["tool_choice"] = "auto"
        touched["tool_choice"] = True
    # `toolrequired`: FORCE a tool call every turn (overrides any existing choice) so the
    # model can never emit a bare no-tool_call stop turn. Targets the goose x GLM-4.7
    # turn-management failure: goose exits on the first no-tool-call message; requiring a
    # tool call removes that exit path. Only when tools are present.
    if "toolrequired" in modes and body.get("tools"):
        body["tool_choice"] = "required"
        touched["tool_choice"] = True
    if "maxtokens" in modes and not body.get("max_tokens"):
        body["max_tokens"] = int(STATE.get("normalize_max_tokens") or 32000)
        touched["max_tokens"] = True
    # `contfinal`: Mistral/Devstral chat template 400s on an assistant-LAST message with
    # add_generation_prompt=True ("Cannot set add_generation_prompt to True when the last
    # message is from the assistant. Consider using continue_final_message instead."). ACR
    # (and other agents that build up multi-part assistant turns) end requests on an assistant
    # message → every such call 400s → empty patches. Fix, applied ONLY when the last message
    # is an assistant message (no-op otherwise): continue that assistant turn instead of
    # starting a new one. Vendor-neutral: models with permissive templates ignore both flags.
    if "contfinal" in modes:
        msgs = body.get("messages")
        if isinstance(msgs, list) and msgs and msgs[-1].get("role") == "assistant":
            body["continue_final_message"] = True
            body["add_generation_prompt"] = False
            touched["contfinal"] = touched.get("contfinal", 0) + 1
    # `stripprefill`: alternative to contfinal for ACR×Devstral(mistral). ACR seeds a SHORT assistant
    # prefill (e.g. "{") to force JSON output; mistral 400s on assistant-last, and contfinal returns
    # only the continuation (missing the "{") → ACR's json.loads → JSONDecodeError. Instead, DROP the
    # short assistant-prefill so the convo ends on user; with response_format=json_object the model
    # then emits a COMPLETE fresh {...} that ACR parses. Only strips SHORT (<=8 char) trailing
    # assistant msgs (prefills), never long accumulated-context turns. Loops to clear stacked prefills.
    if "stripprefill" in modes:
        msgs = body.get("messages")
        while (isinstance(msgs, list) and len(msgs) > 1 and msgs[-1].get("role") == "assistant"
               and len((msgs[-1].get("content") or "").strip()) <= 8):
            msgs.pop()
            touched["stripprefill"] = touched.get("stripprefill", 0) + 1
    if any(touched.values()):
        _log({"run_id": rid, "ts": time.time(), "path": "normalize", **touched})


def _governor_pre(rid: str, body: dict) -> None:
    """Request side: update reject streak from the newest observation, add the
    one-shot warnings (D3/D4/D5), and inject any pending messages."""
    st = _gov_state(rid)
    st["calls"] += 1
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        return
    # newest non-assistant message = this turn's observation
    obs = next((m for m in reversed(msgs) if m.get("role") != "assistant"), None)
    txt = str((obs or {}).get("content"))[:3000]
    st["rej_streak"] = st["rej_streak"] + 1 if _GOV_REJ.search(txt) else 0

    budget = STATE.get("gov_call_budget") or 0
    if budget and st["calls"] >= int(0.8 * budget) and "budget" not in st["warned"]:
        st["warned"].add("budget"); st["pending"].append("budget")
    ctx = STATE.get("gov_ctx_limit") or 0
    if ctx and st["last_prompt_tokens"] >= int(0.85 * ctx) and "ctx" not in st["warned"]:
        st["warned"].add("ctx"); st["pending"].append("ctx")
    if st["calls"] >= 40 and st["edits"] == 0 and "noedit" not in st["warned"]:
        st["warned"].add("noedit"); st["pending"].append("noedit")

    if st["pending"]:
        kinds = list(dict.fromkeys(st["pending"])); st["pending"] = []
        for k in kinds:
            msgs.append({"role": "user", "content": _GOV_MSG[k]})
        _log({"run_id": rid, "ts": time.time(), "path": "governor",
              "injected": kinds, "calls": st["calls"], "dup_run": st["dup_run"],
              "rej_streak": st["rej_streak"], "edits": st["edits"]})
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Per-run TOKEN budget (study 2 fixed decision: timeouts are token-based, not
# wall-clock — wall-clock on a slower GPU biases against thinking mode, which
# decodes more tokens). Mechanical enforcement at the proxy, like the caps:
# once a run's cumulative completion_tokens exceed --run-token-budget, further
# LLM calls get a 429 and the scaffold ends its episode however it normally
# ends on API errors; the runner still harvests the workspace patch
# (exit-path-independent harvest). 0 = disabled. Runs are serial, so the
# table stays tiny; it is keyed by full run_id (never reused across cells).
BUDGET: dict = {}

# Per-run state for --wire-corrector (Paper-6 v1): one small dict per budget
# key holding the one-shot flags (r1_done, r2_*_done, extended) shared by the
# r_wire corrector and r_budget budget policy. Same lifecycle/size logic as BUDGET.
_WIRE_STATE: dict = {}


def _budget_key(run_id: str) -> str:
    # Controller mode: attempts share ONE budget per (agent, instance, cfg) so a
    # fresh retry episode spends the REMAINDER of the task's 262k, keeping the
    # pilot budget-matched against static baselines.
    return _ctl_base(run_id) if STATE.get("controller") else run_id


def _budget_add(run_id: str, usage: dict) -> None:
    if STATE.get("run_token_budget"):
        k = _budget_key(run_id)
        BUDGET[k] = BUDGET.get(k, 0) + ((usage or {}).get("completion_tokens") or 0)
        if len(BUDGET) > 256:
            spent = BUDGET.get(k, 0)
            BUDGET.clear()
            BUDGET[k] = spent


def _budget_exhausted(run_id: str) -> bool:
    limit = STATE.get("run_token_budget") or 0
    return bool(limit) and BUDGET.get(_budget_key(run_id), 0) >= limit


# ---------------------------------------------------------------------------
# Tool-call RESCUE (study-2 H2d mitigation ablation, label q36_think_rescue):
# Qwen3.6 in think mode sometimes closes its think block with a malformed tag
# (e.g. literal `</thinking>`), so vLLM's qwen3 reasoning parser never splits
# the message and the model's `<tool_call>` XML stays trapped in the reasoning
# field -> the scaffold sees an empty message and ends the episode patchless
# (observed 13/15 on goose x q36_think). With --rescue-toolcalls the proxy
# extracts the LAST trapped <tool_call> block and surfaces it as a proper
# OpenAI tool_calls entry. Mechanical, disclosed, logged per-row as
# `toolcall_rescued` — a DIFFERENT serving condition; never mix labels.
_RESCUE_CALL = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>",
                          re.S)
_RESCUE_PARAM = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def _rescue_toolcall(msg: dict) -> bool:
    """If msg has no tool_calls + no content but a tool_call trapped in its
    reasoning, extract it in place. Returns True when a rescue happened."""
    if msg.get("tool_calls") or (msg.get("content") or "").strip():
        return False
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    calls = _RESCUE_CALL.findall(reasoning)
    if not calls:
        return False
    name, body = calls[-1]
    args = {k: v for k, v in _RESCUE_PARAM.findall(body)}
    msg["tool_calls"] = [{"id": "rescue_0", "type": "function",
                          "function": {"name": name.strip(),
                                       "arguments": json.dumps(args)}}]
    return True


# Strong refs to in-flight upstream-drain tasks so they run to completion (and
# log) independently of the client connection / GC. Discarded on done.
_PENDING_DRAINS: set = set()


@app.post("/v1/chat/completions")
@app.post("/v1/completions")
async def completions(request: Request):
    body = await request.json()
    path = request.url.path
    run_id = _run_id(request)

    # Record the agent's full request (for trace capture -> loadgen replay).
    if STATE.get("record_path"):
        _record({"ts": time.time(), "run_id": run_id, "path": path, "kind": "request", "body": body})

    # Token-based run budget (see BUDGET above). Logged so the analysis can
    # separate budget-death from other exits (C4 taxonomy). With
    # --wire-corrector (Paper-6 v1) the flat 429-at-limit is replaced by the
    # adaptive policy in wire_corrector.decide (loop early-stop, one
    # progress-conditioned extension), and a one-shot corrective note may be
    # appended AFTER _record so the trace keeps the agent's original request.
    if STATE.get("wire_corrector") and path == "/v1/chat/completions":
        from agentbench import wire_corrector as _wc
        _wk = _budget_key(run_id)
        _wst = _WIRE_STATE.setdefault(_wk, {})
        _msgs = body.get("messages") or []
        _dec = _wc.decide(BUDGET.get(_wk, 0), STATE.get("run_token_budget") or 0,
                          _msgs, _wst)
        if _dec["action"] == "terminate":
            _log({"run_id": run_id, "ts": time.time(), "path": "wire_corrector",
                  "decision": _dec["reason"], "budget": _dec["budget"],
                  "spent_completion_tokens": BUDGET.get(_wk, 0)})
            return JSONResponse(status_code=429, content={"error": {
                "message": f"episode terminated by budget policy ({_dec['reason']}; "
                           f"{BUDGET.get(_wk, 0)} completion tokens, "
                           f"budget {_dec['budget']}). Episode over.",
                "type": "run_token_budget_exhausted", "code": "budget_exhausted"}})
        if _dec["reason"].startswith("P2"):
            _log({"run_id": run_id, "ts": time.time(), "path": "wire_corrector",
                  "decision": _dec["reason"], "budget": _dec["budget"]})
        _note = _wc.analyze(_msgs, _wst)
        if _note is not None:
            _wc.apply_intervention(body, _note)
            _log({"run_id": run_id, "ts": time.time(), "path": "wire_corrector",
                  "wire_injected": _note[:120]})
    elif _budget_exhausted(run_id):
        _log({"run_id": run_id, "ts": time.time(), "path": "budget_exhausted",
              "spent_completion_tokens": BUDGET.get(run_id, 0),
              "budget": STATE.get("run_token_budget")})
        return JSONResponse(status_code=429, content={"error": {
            "message": "run token budget exhausted "
                       f"({BUDGET.get(run_id, 0)} completion tokens >= "
                       f"{STATE.get('run_token_budget')}). Episode over.",
            "type": "run_token_budget_exhausted", "code": "budget_exhausted"}})

    # Governor v1 (off unless --governor): may append supervisor messages.
    # Runs AFTER _record so the trace keeps the agent's original request; its
    # own injections are logged as {"path": "governor"} lines in the metrics log.
    if STATE.get("governor"):
        _governor_pre(run_id, body)

    # Tool-message normalization (off unless --normalize-tool-messages).
    # Runs AFTER _record so the trace preserves what the agent actually sent.
    # goose x GLM-4.7 dies at 0/66: goose sends `content: null` on assistant
    # tool-call messages (3144x); GLM's chat template mishandles null content
    # and emits a reasoning-then-stop null turn, which goose reads as the final
    # answer and exits. opencode (0 null-content msgs) never triggers it. This
    # coerces null->"" (and optionally sets tool_choice/max_tokens) at the
    # transport layer only; it changes no agent logic and injects no content.
    norm = STATE.get("normalize_tool_messages")
    if norm:
        _normalize_request(run_id, body, norm)

    # Optionally force identical sampling params across agents for fairness.
    forced = STATE.get("force_sampling")
    if forced:
        body.update(forced)

    # P0 controller (--controller): abort gate + M temp bump + D guidance
    # injection. After force_sampling so the M bump overrides the forced
    # temperature; after _record so the trace keeps the agent's original body.
    ctl_resp = _ctl_request_hooks(run_id, body)
    if ctl_resp is not None:
        return ctl_resp
    _v2 = STATE.get("controller_v2")
    if _v2 is not None:
        _v2err = _v2.request_hooks(run_id, body)
        if _v2err is not None:
            return JSONResponse(status_code=429, content=_v2err)

    stream = bool(body.get("stream"))
    if stream:
        # Ensure usage arrives in the final stream chunk (vLLM supports this).
        so = body.get("stream_options") or {}
        so["include_usage"] = True
        body["stream_options"] = so

    t0 = time.time()
    client: httpx.AsyncClient = STATE["client"]
    url = STATE["upstream"] + path

    cm_before = await _cache_counters() if STATE.get("cache_from_metrics") else None

    # H2d rescue mode: force a NON-streaming upstream call so the complete
    # message can be repaired before the scaffold sees it, then synthesize an
    # SSE stream for streaming clients. Upstream TTFT is not measurable in
    # this mode (ttft_s null — disclosed property of the ablation condition).
    if (STATE.get("rescue_toolcalls") or STATE.get("nogiveup")) and path == "/v1/chat/completions":
        want_stream = stream
        body.pop("stream", None)
        body.pop("stream_options", None)
        resp = await client.post(url, json=body, timeout=None)
        data = resp.json()
        usage = data.get("usage") or {}
        choices = data.get("choices") or []
        msg0 = (choices[0].get("message") or {}) if choices else {}
        _budget_add(run_id, usage)
        rescued = _rescue_toolcall(msg0) if STATE.get("rescue_toolcalls") else False
        if rescued and choices:
            choices[0]["finish_reason"] = "tool_calls"
        # nogiveup: GLM(think) x goose — GLM often ENDS its reasoning by stating an
        # intended action ("Let me look at X") but emits NO tool_call and stops.
        # goose reads a no-tool-call reply as "done" and exits with no edit. There
        # is nothing to rescue (no trapped <tool_call>). Re-call upstream with a
        # one-shot nudge to actually emit the tool call, up to --nogiveup N times,
        # until tool_calls appear. The nudge lives ONLY in the proxy's re-call;
        # goose's own conversation history stays clean (it never sees the nudge).
        ng = STATE.get("nogiveup") or 0
        ng_used = 0
        # Fire on ANY premature stop with no tool_call (content may be non-empty:
        # in non-streaming mode GLM populates content on these stops, unlike the
        # streaming runs where it was empty — but goose exits on no-tool-call
        # either way). Require reasoning present so it's a real think-mode turn.
        while (ng and not rescued and not msg0.get("tool_calls")
               and choices and choices[0].get("finish_reason") == "stop"
               and (msg0.get("reasoning_content") or msg0.get("reasoning"))
               and ng_used < ng):
            ng_used += 1
            (body.setdefault("messages", [])).append({"role": "user", "content":
                "You described your next step but did not call any tool. Emit the "
                "tool call NOW to execute it. Do not stop until the fix is applied."})
            resp = await client.post(url, json=body, timeout=None)
            data = resp.json()
            usage = data.get("usage") or {}
            choices = data.get("choices") or []
            msg0 = (choices[0].get("message") or {}) if choices else {}
            _budget_add(run_id, usage)
            if STATE.get("rescue_toolcalls") and _rescue_toolcall(msg0):
                rescued = True
                if choices:
                    choices[0]["finish_reason"] = "tool_calls"
        rec_row = _usage_record(run_id, t0, None, usage, len(choices), path)
        rec_row["finish_reason"] = choices[0].get("finish_reason") if choices else None
        rec_row["reasoning_chars"] = len(msg0.get("reasoning_content") or msg0.get("reasoning") or "")
        rec_row["content_chars"] = len(msg0.get("content") or "")
        rec_row["reasoning_tokens_source"] = (
            "usage" if rec_row.get("reasoning_tokens") is not None else "none")
        rec_row["toolcall_rescued"] = rescued
        if ng_used:
            rec_row["nogiveup_retries"] = ng_used
        _log(rec_row)
        _record_response(run_id, t0, path, msg0 if choices else None, usage)
        if STATE.get("governor"):
            _governor_post(run_id, msg0 if choices else None, usage)
        if not want_stream:
            return JSONResponse(content=data, status_code=resp.status_code)

        async def sgen():
            base = {"id": data.get("id", "chatcmpl-rescue"),
                    "object": "chat.completion.chunk",
                    "created": data.get("created"), "model": data.get("model")}
            delta = {"role": "assistant"}
            if msg0.get("content"):
                delta["content"] = msg0["content"]
            rfield = msg0.get("reasoning_content") or msg0.get("reasoning")
            if rfield:
                delta["reasoning"] = rfield
            if msg0.get("tool_calls"):
                delta["tool_calls"] = [dict(tc, index=i)
                                       for i, tc in enumerate(msg0["tool_calls"])]
            fr = choices[0].get("finish_reason") if choices else "stop"
            yield ("data: " + json.dumps({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}) + "\n\n").encode()
            yield ("data: " + json.dumps({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": fr}]}) + "\n\n").encode()
            yield ("data: " + json.dumps({**base, "choices": [], "usage": usage}) + "\n\n").encode()
            yield b"data: [DONE]\n\n"
        return StreamingResponse(sgen(), media_type="text/event-stream")

    if not stream:
        resp = await client.post(url, json=body, timeout=None)
        data = resp.json()
        usage = data.get("usage") or {}
        choices = data.get("choices") or []
        _budget_add(run_id, usage)
        rec_row = _usage_record(run_id, t0, None, usage, len(choices), path)
        msg0 = (choices[0].get("message") or {}) if choices else {}
        rec_row["finish_reason"] = choices[0].get("finish_reason") if choices else None
        rec_row["reasoning_chars"] = len(msg0.get("reasoning_content") or msg0.get("reasoning") or "")
        rec_row["content_chars"] = len(msg0.get("content") or "")
        # Non-streaming has no chunk meter; reasoning_tokens stays as the
        # server reported it (None if usage lacks details — agents stream).
        rec_row["reasoning_tokens_source"] = (
            "usage" if rec_row.get("reasoning_tokens") is not None else "none")
        if cm_before is not None:
            rec_row.update(_metrics_cache_fields(cm_before, await _cache_counters()))
        if STATE.get("watchdog") or STATE.get("controller"):
            dup = _wd_note(run_id, msg0.get("content") or "", msg0.get("tool_calls"))
            rec_row["wd_dup_run"] = dup
            _ctl_on_response(run_id, dup)
        if STATE.get("controller_v2") is not None:
            STATE["controller_v2"].on_response(
                run_id, (choices[0].get("message") if choices else None), usage,
                finish_reason=(choices[0].get("finish_reason") if choices else None))
        _log(rec_row)
        # Trace the LLM response (full assistant message: content + tool_calls + reasoning).
        _record_response(run_id, t0, path, (choices[0].get("message") if choices else None), usage)
        if STATE.get("governor"):
            _governor_post(run_id, (choices[0].get("message") if choices else None), usage)
        return JSONResponse(content=data, status_code=resp.status_code)

    # The upstream is drained by a task that is INDEPENDENT of the client
    # connection, so the metering row + response trace are written even when the
    # agent closes the stream early — e.g. right after finish_reason, before the
    # trailing usage-only chunk (forced via include_usage above). Over the SSH
    # tunnel that trailing chunk is delayed, so goose routinely closed first; with
    # the old inline-gen()+log-after-loop the client cancel killed gen() before
    # _log ran and ~85% of rows were silently dropped (vLLM ground truth 90 vs 15
    # logged). vLLM has already generated everything server-side, so the detached
    # drain finishes and logs full usage regardless of the client.
    q: asyncio.Queue = asyncio.Queue()

    async def drain():
        ttft = None
        usage = {}
        sample: list[str] = []
        rec = STATE.get("record_path") or STATE.get("governor") or STATE.get("watchdog")
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        # Char + chunk counters are kept UNCONDITIONALLY (independent of
        # --record): a value-level reasoning-vs-content split per row. vLLM
        # streams one token per delta chunk (verified exactly on the L40S:
        # 400 reasoning chunks == usage completion_tokens 400), so the chunk
        # counts double as an exact token split when the server's usage lacks
        # completion_tokens_details (e.g. vLLM 0.19.x).
        content_chars = 0
        reasoning_chars = 0
        content_chunks = 0
        reasoning_chunks = 0
        tool_chunks = 0
        tool_calls: dict = {}     # index -> {id, type, function:{name, arguments}}
        finish_reason = None
        cm_after = None
        try:
            async with client.stream("POST", url, json=body, timeout=None) as upstream:
                async for line in upstream.aiter_lines():
                    # Defensive SSE parse: tolerate a missing space after "data:",
                    # a leading BOM, and trailing "\r".
                    s = line.lstrip("﻿").rstrip("\r")
                    if STATE.get("debug_sse") and len(sample) < 16:
                        sample.append(line)
                    if s.startswith("data:"):
                        payload = s[len("data:"):].lstrip()
                        if payload and payload != "[DONE]":
                            if ttft is None:
                                ttft = time.time() - t0
                            try:
                                chunk = json.loads(payload)
                                if chunk.get("usage"):
                                    usage = chunk["usage"]
                                for ch in chunk.get("choices") or []:
                                    delta = ch.get("delta") or {}
                                    if delta.get("content"):
                                        content_chars += len(delta["content"])
                                        content_chunks += 1
                                        if rec:
                                            content_parts.append(delta["content"])
                                    # vLLM <=0.18 streams `reasoning_content`;
                                    # >=0.19 renamed it `reasoning`. Accept both.
                                    r_delta = delta.get("reasoning_content") or delta.get("reasoning")
                                    if r_delta:
                                        reasoning_chars += len(r_delta)
                                        reasoning_chunks += 1
                                        if rec:
                                            reasoning_parts.append(r_delta)
                                    if delta.get("tool_calls"):
                                        tool_chunks += 1
                                    if rec:
                                        for tc in delta.get("tool_calls") or []:
                                            slot = tool_calls.setdefault(
                                                tc.get("index", 0),
                                                {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                                            if tc.get("id"):
                                                slot["id"] = tc["id"]
                                            fn = tc.get("function") or {}
                                            if fn.get("name"):
                                                slot["function"]["name"] += fn["name"]
                                            if fn.get("arguments"):
                                                slot["function"]["arguments"] += fn["arguments"]
                                    if ch.get("finish_reason"):
                                        finish_reason = ch["finish_reason"]
                            except json.JSONDecodeError:
                                pass
                    q.put_nowait(line)   # unbounded queue: never blocks, never awaits in the hot loop
            # Cache counter fetch (an await) is done HERE, not in finally, so the
            # finally can be fully synchronous and thus cancellation-proof: the
            # metering row is written no matter what happens to this task.
            if cm_before is not None:
                cm_after = await _cache_counters()
        except Exception:
            pass
        finally:
            q.put_nowait(None)  # sentinel: unblock the forwarder (upstream done/errored)
            if STATE.get("debug_sse") and sample:
                try:
                    with open(STATE["log_path"] + ".sse_sample", "w") as fh:
                        fh.write("\n".join(sample))
                except OSError:
                    pass
                STATE["debug_sse"] = False
            _budget_add(run_id, usage)
            rec_row = _usage_record(run_id, t0, ttft, usage, 1, path)
            rec_row["finish_reason"] = finish_reason
            rec_row["reasoning_chars"] = reasoning_chars
            rec_row["content_chars"] = content_chars
            # Fallback reasoning-token meter when usage lacks details. Chunk
            # counts are 1:1 with tokens on some configs (vLLM 0.19.1/L40S:
            # verified 400==400) but COALESCE on others (0.25.1/H100: 286
            # chunks for 300 tokens), so apportion the EXACT usage total by
            # chunk share instead of trusting raw counts. Tool-call deltas
            # count in the denominator (agent traffic is mostly tool tokens).
            # All-reasoning and zero-reasoning calls stay exact by identity;
            # purity (OFF -> 0) is preserved exactly.
            rec_row["reasoning_chunks"] = reasoning_chunks
            rec_row["content_chunks"] = content_chunks
            rec_row["tool_chunks"] = tool_chunks
            if rec_row.get("reasoning_tokens") is None:
                total = (usage or {}).get("completion_tokens")
                denom = reasoning_chunks + content_chunks + tool_chunks
                if total is not None and denom > 0:
                    rec_row["reasoning_tokens"] = round(total * reasoning_chunks / denom)
                    rec_row["reasoning_tokens_source"] = "stream_ratio"
                else:
                    rec_row["reasoning_tokens"] = reasoning_chunks
                    rec_row["reasoning_tokens_source"] = "stream_chunks"
            else:
                rec_row["reasoning_tokens_source"] = "usage"
            if cm_before is not None and cm_after is not None:
                rec_row.update(_metrics_cache_fields(cm_before, cm_after))
            if STATE.get("watchdog") or STATE.get("controller"):
                dup = _wd_note(run_id, "".join(content_parts),
                               [tool_calls[i] for i in sorted(tool_calls)])
                rec_row["wd_dup_run"] = dup
                _ctl_on_response(run_id, dup)
            if STATE.get("controller_v2") is not None:
                _m2 = {"content": "".join(content_parts),
                       "tool_calls": [tool_calls[i] for i in sorted(tool_calls)]}
                STATE["controller_v2"].on_response(run_id, _m2, usage,
                                                   finish_reason=rec_row.get("finish_reason"))
            _log(rec_row)
            if rec:
                msg: dict = {}
                if content_parts:
                    msg["content"] = "".join(content_parts)
                if reasoning_parts:
                    msg["reasoning_content"] = "".join(reasoning_parts)
                if tool_calls:
                    msg["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
                if finish_reason:
                    msg["finish_reason"] = finish_reason
                if STATE.get("record_path"):
                    _record_response(run_id, t0, path, msg, usage)
                if STATE.get("governor"):
                    _governor_post(run_id, msg, usage)

    # Fire-and-forget: the drain task reads the FULL upstream independently of the
    # client, so it always reaches its (synchronous) finally and logs — even when
    # the agent closes the stream after finish_reason, before the trailing
    # usage-only chunk. Kept in a module set so the GC / request teardown can't
    # cancel or collect it. (Old inline-log-after-loop dropped ~90% of rows over
    # the tunnel: vLLM 111 vs 10 logged.)
    task = asyncio.create_task(drain())
    _PENDING_DRAINS.add(task)
    task.add_done_callback(_PENDING_DRAINS.discard)

    async def gen():
        while True:
            line = await q.get()
            if line is None:
                break
            yield (line + "\n").encode()

    return StreamingResponse(gen(), media_type="text/event-stream")


def _norm_responses_usage(u: dict) -> dict:
    """Map OpenAI *Responses API* usage -> the chat-style usage schema the loggers
    expect, so /v1/responses calls (Codex CLI) land in requests.jsonl identically:
    input_tokens->prompt_tokens, output_tokens->completion_tokens, and
    input_tokens_details.cached_tokens preserved for cache_hit_rate."""
    u = u or {}
    d = u.get("input_tokens_details") or {}
    od = u.get("output_tokens_details") or {}
    return {
        "prompt_tokens": u.get("input_tokens"),
        "completion_tokens": u.get("output_tokens"),
        "total_tokens": u.get("total_tokens"),
        "prompt_tokens_details": {"cached_tokens": d.get("cached_tokens")},
        "completion_tokens_details": {"reasoning_tokens": od.get("reasoning_tokens")},
    }


def _responses_output_text(output: list) -> str:
    """Concatenate assistant text from a Responses `output` item list."""
    texts = []
    for item in output or []:
        for c in (item.get("content") or []):
            if c.get("type") == "output_text" and c.get("text"):
                texts.append(c["text"])
    return "".join(texts)


@app.post("/v1/responses")
async def responses(request: Request):
    """Metered passthrough for the OpenAI Responses API — required for Codex CLI,
    which (>=~0.14) DROPPED chat-completions support (`wire_api="chat"` errors) and
    speaks only /v1/responses. vLLM serves this endpoint and returns usage (incl.
    input_tokens_details.cached_tokens), so we forward transparently and log usage in
    our normal schema; the agent stays metered like every chat-completions agent."""
    body = await request.json()
    path = request.url.path
    run_id = _run_id(request)
    if STATE.get("record_path"):
        _record({"ts": time.time(), "run_id": run_id, "path": path, "kind": "request", "body": body})

    forced = STATE.get("force_sampling")
    if forced:
        body.update(forced)

    stream = bool(body.get("stream"))
    t0 = time.time()
    client: httpx.AsyncClient = STATE["client"]
    url = STATE["upstream"] + path

    if not stream:
        resp = await client.post(url, json=body, timeout=None)
        data = resp.json()
        usage = _norm_responses_usage(data.get("usage") or {})
        _log(_usage_record(run_id, t0, None, usage, 1, path))
        _record_response(run_id, t0, path,
                         {"output_text": _responses_output_text(data.get("output") or []),
                          "status": data.get("status")}, usage)
        return JSONResponse(content=data, status_code=resp.status_code)

    async def gen():
        ttft = None
        usage = {}
        rec = STATE.get("record_path")
        parts: list[str] = []
        async with client.stream("POST", url, json=body, timeout=None) as upstream:
            async for line in upstream.aiter_lines():
                s = line.lstrip("﻿").rstrip("\r")
                if s.startswith("data:"):
                    payload = s[len("data:"):].lstrip()
                    if payload and payload != "[DONE]":
                        try:
                            ev = json.loads(payload)
                            if ev.get("type") == "response.output_text.delta":
                                if ttft is None:
                                    ttft = time.time() - t0
                                if rec and ev.get("delta"):
                                    parts.append(ev["delta"])
                            # usage rides the terminal response.completed event
                            u = ev.get("usage") or (ev.get("response") or {}).get("usage")
                            if u and u.get("input_tokens") is not None:
                                usage = u
                        except json.JSONDecodeError:
                            pass
                yield (line + "\n").encode()
        nusage = _norm_responses_usage(usage)
        _log(_usage_record(run_id, t0, ttft, nusage, 1, path))
        if rec:
            _record_response(run_id, t0, path, {"output_text": "".join(parts)}, nusage)

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/v1/models")
async def models():
    client: httpx.AsyncClient = STATE["client"]
    resp = await client.get(STATE["upstream"] + "/v1/models", timeout=30)
    return JSONResponse(content=resp.json(), status_code=resp.status_code)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", default="http://localhost:8000")
    p.add_argument("--upstream-key", default=None,
                   help="Bearer token sent to the upstream API (e.g. Mistral cloud). "
                        "Falls back to env MISTRAL_API_KEY / OPENAI_API_KEY. Local vLLM needs none.")
    p.add_argument("--port", type=int, default=8010)
    p.add_argument("--log", default="results/requests.jsonl")
    p.add_argument("--run-id-file", default="results/.current_run_id")
    p.add_argument("--force-sampling", default=None,
                   help='JSON dict merged into every request, e.g. \'{"temperature":0.0,"top_p":1.0}\'')
    p.add_argument("--record", default=None,
                   help="capture the full conversation to this file (one JSON/line). Two kinds: "
                        "kind='request' {..,body} (the agent's messages/tools/params — replayable "
                        "by scripts/loadgen.py) and kind='response' {..,response,usage,cache_hit_rate} "
                        "(the LLM's assistant reply: content + reasoning + tool_calls).")
    p.add_argument("--watchdog-log", action="store_true",
                   help="W2 perseveration watchdog in LOG-ONLY mode: stamps wd_dup_run "
                        "(consecutive lag<=2 duplicate-response count) into every metering "
                        "row and prints once when a run crosses the threshold (20). Never "
                        "kills or modifies anything — safe for baseline cells; phase 2 "
                        "(enforcement) only after log-mode precision is validated.")
    p.add_argument("--no-debug-sse", action="store_true",
                   help="disable the one-shot raw-SSE dump (<log>.sse_sample) used to verify "
                        "upstream stream format")
    p.add_argument("--governor", action="store_true",
                   help="enable the v1 stuck-run governor (docs/ADAPTER_LAYER_PLAN.md): "
                        "D1 exact-dup>=3 / D2 reject-streak>=4 -> alarm, persist -> quit; "
                        "D3/D4 budget+context warnings; D5 no-edit nudge (alarm-only). "
                        "OFF by default — runs with it on are a DIFFERENT scaffold config; "
                        "use a distinct CACHE_CFG label, never mix with baseline cells.")
    p.add_argument("--governor-call-budget", type=int, default=0,
                   help="per-run call budget for the D3 warning (fires once at 80%%); "
                        "0 disables D3. Set to the agent's known cap (e.g. 150 for mini).")
    p.add_argument("--governor-ctx-limit", type=int, default=131072,
                   help="model context limit for the D4 warning (fires once at 85%%)")
    p.add_argument("--rescue-toolcalls", action="store_true",
                   help="H2d mitigation (study-2 ablation): extract tool calls trapped in the "
                        "reasoning field by malformed think-closures and surface them as real "
                        "tool_calls. Forces non-streaming upstream (ttft_s null). A DIFFERENT "
                        "serving condition — use a distinct cache_cfg label (q36_think_rescue).")
    p.add_argument("--nogiveup", type=int, default=0, metavar="N",
                   help="goose x GLM(think) fix: when the model returns a bare stop (no tool_call, "
                        "no content, but reasoning that STATES an intended action), re-call upstream "
                        "with a one-shot 'emit the tool call now' nudge up to N times until a tool_call "
                        "appears, so goose never sees the premature stop. Forces non-streaming (ttft_s "
                        "null); nudge is invisible to the agent. A DIFFERENT serving condition — label it "
                        "(e.g. glm47f_think_nogiveup). Retries count toward --run-token-budget.")
    p.add_argument("--run-token-budget", type=int, default=0,
                   help="per-run cumulative completion-token budget (0 = off). Once a "
                        "run_id's completion tokens reach this, further calls get a 429 "
                        "(study-2 token-based timeout; wall-clock timeouts bias against "
                        "thinking mode on slow GPUs). Applies to chat/completions paths.")
    p.add_argument("--wire-corrector", action="store_true",
                   help="Paper-6 v1 serving condition (R-wire + R-budget, "
                        "agentbench/wire_corrector.py): one-shot corrective note on "
                        "loops/repeated-failure signatures, and adaptive budget "
                        "termination (loop early-stop; one progress-conditioned "
                        "+25%% extension) replacing the flat 429 at the budget. "
                        "Default OFF — a DIFFERENT serving condition; never mix "
                        "its runs with baseline tags. Every action is logged as "
                        "path=wire_corrector rows")
    p.add_argument("--cache-from-metrics", action="store_true",
                   help="derive per-call cached_tokens/cache_hit_rate from vLLM's prometheus "
                        "prefix-cache counters (before/after delta). For serving builds whose "
                        "usage lacks prompt_tokens_details. ONLY valid for serial (one-agent) "
                        "runs — concurrent clients would interleave the deltas.")
    p.add_argument("--normalize-tool-messages", default=None,
                   help="transport-layer request fixups for scaffold<->model interface bugs "
                        "(comma-set): `content` coerces assistant content null->\"\" "
                        "(goose x GLM-4.7 fix: GLM mishandles null content on tool-call "
                        "messages -> null turn -> premature termination); `toolchoice` sets "
                        "tool_choice=auto when tools present and unset; `maxtokens` sets a "
                        "max_tokens default when unset. OFF by default. A run with it on is a "
                        "DIFFERENT harness config — use a distinct cache_cfg label and footnote "
                        "it. The trace records the ORIGINAL request; effects are logged as "
                        "{path:normalize} lines.")
    p.add_argument("--normalize-max-tokens", type=int, default=32000,
                   help="max_tokens value used by --normalize-tool-messages=maxtokens")
    p.add_argument("--controller-v2", default=None, metavar="CAMPAIGN",
                   help="V2 live controller (paper-4 phase B): LiveMonitor + "
                        "detectors + persistence ladder from scripts/p4_*, "
                        "driving the same M/D/S actuation points as --controller. "
                        "Value = campaign/arm id written into every CDR record.")
    p.add_argument("--cdr-out", default="results/controller_records.jsonl",
                   help="CDR stream for --controller-v2 (obs/diag/act/out records)")
    p.add_argument("--s-mode", default="shadow", choices=["shadow", "live"],
                   help="V2 abort channel mode. Default shadow: the S action is "
                        "recorded and NOT executed (pre-registered: precision "
                        "0.821 on 524-run replay keeps S log-only until live "
                        "M/D clearance is measured).")
    p.add_argument("--controller", action="store_true",
                   help="P0 controller (paper-4 pilot): rule detectors on the W2 duplicate "
                        "counter drive an M->D->S escalation ladder (temperature bump -> one "
                        "bounded guidance injection -> episode abort via 429 controller_abort "
                        "+ retry-queue entry). Attempts share ONE token budget per instance. "
                        "OFF by default; a run with it on is a DIFFERENT harness config — use "
                        "a distinct cache_cfg label. All actions -> --controller-actions.")
    p.add_argument("--controller-actions", default="results/actions.jsonl",
                   help="append-only provenance log of every controller detection/action")
    p.add_argument("--controller-thresholds", default="6,10,20",
                   help="dup-run thresholds for M,D,S (S also requires M and D already "
                        "fired — persistence-after-intervention, per V0 findings)")
    p.add_argument("--retry-queue", default="results/.control/retry_queue",
                   help="file the S-stage appends aborted instances to; the runner drains "
                        "it at cell end (one fresh episode within the remaining budget)")
    args = p.parse_args()

    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    _ukey = args.upstream_key or os.environ.get("MISTRAL_API_KEY") or os.environ.get("OPENAI_API_KEY")
    _uheaders = {"Authorization": f"Bearer {_ukey}"} if _ukey else {}
    STATE.update(
        upstream=args.upstream.rstrip("/"),
        log_path=args.log,
        run_id_file=args.run_id_file,
        client=httpx.AsyncClient(headers=_uheaders),
        force_sampling=json.loads(args.force_sampling) if args.force_sampling else None,
        record_path=args.record,
        debug_sse=not args.no_debug_sse,
        governor=args.governor,
        gov_call_budget=args.governor_call_budget,
        gov_ctx_limit=args.governor_ctx_limit,
        cache_from_metrics=args.cache_from_metrics,
        run_token_budget=args.run_token_budget,
        wire_corrector=args.wire_corrector,
        rescue_toolcalls=args.rescue_toolcalls,
        nogiveup=args.nogiveup,
        watchdog=args.watchdog_log,
        normalize_tool_messages=args.normalize_tool_messages,
        normalize_max_tokens=args.normalize_max_tokens,
        controller=args.controller,
        controller_actions=args.controller_actions,
        controller_thresholds=tuple(int(x) for x in args.controller_thresholds.split(",")),
        retry_queue=args.retry_queue,
    )
    STATE["controller_v2"] = None
    if args.controller_v2:
        from agentbench.controller_v2 import LiveController
        STATE["controller_v2"] = LiveController(args.controller_v2, args.cdr_out,
                                                s_mode=args.s_mode)
        print(f"[controller-v2] campaign={args.controller_v2} s_mode={args.s_mode} "
              f"cdr={args.cdr_out}", flush=True)
    if args.record:
        Path(args.record).parent.mkdir(parents=True, exist_ok=True)
    uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
