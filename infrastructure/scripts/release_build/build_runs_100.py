#!/usr/bin/env python3
"""Per-run metrics for the full /100 grid -> paper1_release/final_100/runs_100.csv

One row per (model, agent, instance): outcome + failure class + metering-derived
length/iterations/tokens/truncations (ALL cells) + transcript-derived steps and
error events (cells with rendered transcripts).
"""
import os, csv, glob, gzip, json, statistics as st

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RBB = os.path.join(REPO, "results_box_backup")
TR = os.path.join(RBB, "analysis", "transcripts")
OUT = os.path.join(REPO, "paper1_release", "final_100")
T100 = set(open(os.path.join(REPO, "configs", "instances_100.txt")).read().split())

# (model, agent) -> (cell parts, transcript dirs)
from build_data_manifest_100 import CELLS  # reuse the authoritative map

solved = {}
grid_cells = set()
for r in csv.DictReader(open(os.path.join(OUT, "solve_matrix_100.csv"))):
    solved[(r["model"], r["agent"], r["instance"])] = r["solved"] == "1"
    grid_cells.add((r["model"], r["agent"]))
# every cell (incl. acr x devstral) is a full grid cell — no frozen grid
for cell in glob.glob(os.path.join(OUT, "cells", "*", "report.json")):
    rep = json.load(open(cell))
    if rep.get("SUPPLEMENTARY"):
        for iid in rep["resolved_ids"]:
            solved[(rep["model"], rep["agent"], iid)] = True
cls = {}
for r in csv.DictReader(open(os.path.join(OUT, "failure_labels_100.csv"))):
    cls[(r["model"], r["agent"], r["instance"])] = r["cls"]

rows = []
for (model, agent), c in sorted(CELLS.items()):
    if not c["parts"]:
        continue
    # ---- metering: aggregate per instance across parts
    # Include .gz metering files (openhands__devstral_67v3 is gz-only) and
    # dedup on (instance, ts): some parts hold the same rows both plain and
    # gzipped (e.g. requests_merged.jsonl + requests.*.jsonl.gz). ts has
    # microsecond resolution and runs are serial, so it is a safe call key.
    # The agent filter on run_id is REQUIRED: cache_cfg-named files can carry
    # several agents' traffic (requests.devstral_67v3.jsonl.gz = goose + mini).
    # Allowed cache_cfg tags for this cell, derived from the curated release
    # trace (the cfg-filtered source of record). Excludes smoke/gate/practice
    # runs that share raw log files with study runs (e.g. qwen_minismoke).
    allowed_cfgs = set()
    _tr = os.path.join(OUT, "cells", f"{model}__{agent}", "trace.jsonl.gz")
    if os.path.exists(_tr):
        for _line in gzip.open(_tr, mode="rt", errors="replace"):
            try:
                _rid = json.loads(_line).get("run_id", "")
            except Exception:
                continue
            _p = _rid.split("/")
            if len(_p) >= 4:
                allowed_cfgs.add(_p[-1])
    met = {}
    seen = set()
    for part in c["parts"]:
        files = (glob.glob(os.path.join(RBB, part, "requests*.jsonl"))
                 + glob.glob(os.path.join(RBB, part, "requests*.jsonl.gz")))
        for f in files:
            opener = gzip.open if f.endswith(".gz") else open
            for line in opener(f, mode="rt", errors="replace"):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                rid = (r.get("run_id") or "").split("/")
                if len(rid) < 2: continue
                a, inst = rid[0], rid[1]
                if a != agent or inst not in T100: continue
                if allowed_cfgs and rid[-1] not in allowed_cfgs: continue
                # transport-audit rows (path="normalize", ACR x Devstral only) are
                # proxy bookkeeping, not model calls — exclude from metering aggregates
                if r.get("path") == "normalize": continue
                key = (inst, r.get("ts"))
                if key in seen: continue
                seen.add(key)
                m = met.setdefault(inst, dict(calls=0, ptok=0, ctok=0, cached=0, trunc=0, ttft=[]))
                m["calls"] += 1
                m["ptok"] += r.get("prompt_tokens") or 0
                m["ctok"] += r.get("completion_tokens") or 0
                m["cached"] += r.get("cached_tokens") or 0
                if (r.get("finish_reason") or "") == "length": m["trunc"] += 1
                if r.get("ttft_s") is not None: m["ttft"].append(r["ttft_s"])
    # ---- opencode x qwen: 66-core request metering lost with its pod; reconstruct
    # per-run calls/tokens from the release trace's response usage (validated
    # recovery, same logic as consolidate_telemetry.py / recover_opencode_qwen_metering.py)
    if (model, agent) == ("qwen", "opencode"):
        tr = os.path.join(OUT, "cells", "qwen__opencode", "trace.jsonl.gz")
        recon = {}
        for line in gzip.open(tr, mode="rt", errors="replace"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            u = r.get("usage")
            if not u:
                continue
            rid = (r.get("run_id") or "").split("/")
            if len(rid) < 2 or rid[0] != agent or rid[1] not in T100:
                continue
            inst = rid[1]
            if inst in met:
                continue  # keep real metered rows for the surviving tasks
            mm = recon.setdefault(inst, dict(calls=0, ptok=0, ctok=0, cached=0, trunc=0, ttft=[]))
            mm["calls"] += 1
            mm["ptok"] += u.get("prompt_tokens") or 0
            mm["ctok"] += u.get("completion_tokens") or 0
            det = u.get("prompt_tokens_details") or {}
            mm["cached"] += det.get("cached_tokens") or 0
            if (r.get("finish_reason") or "") == "length":
                mm["trunc"] += 1
        met.update(recon)

    # ---- run_meta: wall clock + patch flag
    rmeta = {}
    for part in c["parts"]:
        for f in glob.glob(os.path.join(RBB, part, "run_meta*.jsonl")):
            for line in open(f, errors="replace"):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("instance_id") in T100:
                    rmeta[r["instance_id"]] = r
    # ---- transcripts: steps + error events
    tmet = {}
    for ts in (c.get("transcripts") or []):
        if not ts: continue
        for f in glob.glob(os.path.join(TR, ts, "*.txt")):
            inst = os.path.basename(f)[:-4]
            if inst not in T100: continue
            txt = open(f, errors="replace").read()
            steps = txt.count("· ASSISTANT") or txt.count(" LLM CALL ")
            tmet[inst] = dict(
                steps=steps,
                tracebacks=txt.count("Traceback (most recent call last)"),
                mnfe=txt.count("ModuleNotFoundError"),
                syntax_err=txt.count("SyntaxError"),
            )
    insts = set(met) | set(tmet) | {i for (m, a, i) in solved if m == model and a == agent}
    for inst in sorted(insts & T100):
        m = met.get(inst, {})
        t = tmet.get(inst, {})
        rm = rmeta.get(inst, {})
        rows.append(dict(
            model=model, agent=agent, instance=inst,
            in_grid=int((model, agent) in grid_cells),
            solved=int(solved.get((model, agent, inst), False)),
            failure_class=cls.get((model, agent, inst), ""),
            llm_calls=m.get("calls", ""),
            prompt_tok=m.get("ptok", ""), completion_tok=m.get("ctok", ""),
            total_tok=(m.get("ptok", 0) + m.get("ctok", 0)) if m else "",
            cached_tok=m.get("cached", ""),
            truncations=m.get("trunc", ""),
            ttft_med_s=round(st.median(m["ttft"]), 3) if m.get("ttft") else "",
            wall_clock_s=rm.get("wall_clock_s", ""),
            patch_nonempty=rm.get("patch_nonempty", ""),
            transcript_steps=t.get("steps", ""),
            err_tracebacks=t.get("tracebacks", ""),
            err_module_not_found=t.get("mnfe", ""),
            err_syntax=t.get("syntax_err", ""),
        ))

fields = list(rows[0].keys())
with open(os.path.join(OUT, "runs_100.csv"), "w") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader(); w.writerows(rows)
print(f"{len(rows)} rows -> {OUT}/runs_100.csv")
import collections
cov = collections.Counter()
for r in rows:
    cov[(r["model"], r["agent"])] += 1
for k in sorted(cov):
    n_met = sum(1 for r in rows if (r["model"], r["agent"]) == k and r["llm_calls"] != "")
    n_ts = sum(1 for r in rows if (r["model"], r["agent"]) == k and r["transcript_steps"] != "")
    print(f"{k[0]:9s} {k[1]:15s} rows {cov[k]:3d}  metered {n_met:3d}  transcripted {n_ts:3d}")
