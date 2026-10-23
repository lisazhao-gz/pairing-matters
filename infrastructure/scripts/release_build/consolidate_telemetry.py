#!/usr/bin/env python3
"""Consolidate request-level serving telemetry for the public artifact.

For each of the 18 paper pairings (6 harnesses x 3 models), merge the
requests*.jsonl(.gz) metering files of that cell's parts (per the
build_data_manifest_100 CELLS map), filtered to the pairing's own run_ids and
the 100 study tasks, deduplicated on (instance, ts) -- exactly the logic of
scripts/build_runs_100.py, so the released telemetry backs runs_100.csv
row-for-row.

Special case (documented in DATA_MANIFEST.md): the 66-core requests log of
opencode x qwen was lost with its serving pod; its request rows are
reconstructed here from the cell trace's response usage fields (validated
recovery: on the 34 surviving metered tasks, trace-derived totals equal the
metered totals exactly). Reconstructed rows carry
"reconstructed_from_trace": true and no latency/TTFT.

Output: <artifact>/telemetry/<model>__<agent>/requests.jsonl.gz
Then VERIFIES per-run call and token counts against runs_100.csv and fails
loudly on any undocumented mismatch.
"""
import os, sys, glob, gzip, json, csv, collections

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from build_data_manifest_100 import CELLS

RBB = os.path.join(ROOT, 'results_box_backup')
REL = os.path.join(ROOT, 'paper1_release', 'final_100')
ART = sys.argv[1] if len(sys.argv) > 1 else '/workspace/study-artifact'
T100 = set(l.strip() for l in open(os.path.join(REL, 'tasks', 'instances_100.txt')) if l.strip())
AG = ['opencode', 'openhands', 'mini-swe-agent', 'sweagent', 'acr', 'agentless']
MODELS = ['qwen', 'glm', 'devstral']

def allowed_cfgs(model, agent):
    """Valid cache_cfg tags for a cell, from the curated release trace."""
    out = set()
    tr = os.path.join(REL, 'cells', f'{model}__{agent}', 'trace.jsonl.gz')
    if os.path.exists(tr):
        for line in gzip.open(tr, mode='rt', errors='replace'):
            try:
                p = json.loads(line).get('run_id', '').split('/')
            except Exception:
                continue
            if len(p) >= 4:
                out.add(p[-1])
    return out

def cell_rows(model, agent):
    rows, seen = [], set()
    ok_cfgs = allowed_cfgs(model, agent)
    for part in CELLS[(model, agent)]['parts']:
        files = (glob.glob(os.path.join(RBB, part, 'requests*.jsonl'))
                 + glob.glob(os.path.join(RBB, part, 'requests*.jsonl.gz')))
        for f in files:
            opener = gzip.open if f.endswith('.gz') else open
            for line in opener(f, mode='rt', errors='replace'):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                rid = (r.get('run_id') or '').split('/')
                if len(rid) < 2 or rid[0] != agent or rid[1] not in T100:
                    continue
                if ok_cfgs and rid[-1] not in ok_cfgs:
                    continue  # smoke/gate/practice runs sharing the raw log
                key = (rid[1], r.get('ts'))
                if key in seen:
                    continue
                seen.add(key)
                rows.append(r)
    return rows, seen

def reconstruct_opencode_qwen(seen):
    """Rows for opencode x qwen instances absent from the metered log,
    rebuilt from the cell trace's response usage (same as the validated
    recover_opencode_qwen_metering.py)."""
    out = []
    tr = os.path.join(REL, 'cells', 'qwen__opencode', 'trace.jsonl.gz')
    metered_insts = {i for (i, _) in seen}
    with gzip.open(tr, 'rt', errors='replace') as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            u = r.get('usage')
            if not u:
                continue
            p = (r.get('run_id') or '').split('/')
            if len(p) < 2 or p[0] != 'opencode' or p[1] not in T100:
                continue
            if p[1] in metered_insts:
                continue  # keep the real metered rows for the 34 surviving tasks
            det = (u.get('prompt_tokens_details') or {})
            out.append({
                'run_id': r.get('run_id'), 'ts': r.get('ts'),
                'path': '/v1/chat/completions',
                'prompt_tokens': u.get('prompt_tokens'),
                'completion_tokens': u.get('completion_tokens'),
                'total_tokens': u.get('total_tokens'),
                'cached_tokens': det.get('cached_tokens'),
                'finish_reason': r.get('finish_reason'),
                'reconstructed_from_trace': True,
            })
    return out

# documented telemetry gaps (INTEGRITY_REPORT / DATA_MANIFEST): runs whose
# telemetry is permanently lost or that produced no traffic.
LOST = {}  # all gaps filled by the 2026-09-15 rerun-8 replacements

os.makedirs(os.path.join(ART, 'telemetry'), exist_ok=True)
runs = {}
for r in csv.DictReader(open(os.path.join(ART, 'data', 'runs_100.csv'))):
    runs[(r['model'], r['agent'], r['instance'])] = r

bad = 0
for m in MODELS:
    for a in AG:
        rows, seen = cell_rows(m, a)
        if (m, a) == ('qwen', 'opencode'):
            rows += reconstruct_opencode_qwen(seen)
        rows.sort(key=lambda r: (r.get('run_id') or '', r.get('ts') or 0))
        cd = os.path.join(ART, 'telemetry', f'{m}__{a}')
        os.makedirs(cd, exist_ok=True)
        with gzip.open(os.path.join(cd, 'requests.jsonl.gz'), 'wt') as w:
            for r in rows:
                w.write(json.dumps(r) + '\n')
        # verify against runs_100.csv
        agg = collections.defaultdict(lambda: [0, 0])
        for r in rows:
            # transport-audit rows (path="normalize") stay in the released telemetry
            # (raw record) but are not model calls; runs_100.csv excludes them.
            if r.get('path') == 'normalize':
                continue
            inst = r['run_id'].split('/')[1]
            agg[inst][0] += 1
            agg[inst][1] += (r.get('prompt_tokens') or 0) + (r.get('completion_tokens') or 0)
        n_ok = n_chk = 0
        for inst, (calls, tok) in agg.items():
            rr = runs.get((m, a, inst))
            if not rr or not rr['llm_calls']:
                continue
            n_chk += 1
            if int(rr['llm_calls']) == calls and int(rr['total_tok']) == tok:
                n_ok += 1
            else:
                bad += 1
                print(f'  MISMATCH {m}/{a}/{inst}: rel {calls}/{tok} vs runs '
                      f'{rr["llm_calls"]}/{rr["total_tok"]}')
        missing = [i for (mm, aa, i), rr in runs.items()
                   if mm == m and aa == a and rr['llm_calls'] and i not in agg
                   and i not in LOST.get((m, a), set())]
        print(f'{m:9s} {a:15s} rows={len(rows):6d} runs_checked={n_chk:3d} '
              f'exact={n_ok:3d} unmatched_runs={len(missing)}')
        for i in missing:
            bad += 1
            print(f'  NO TELEMETRY for metered run {m}/{a}/{i}')
print('RESULT:', 'FAIL' if bad else 'ALL VERIFIED', f'(mismatches={bad})')
sys.exit(1 if bad else 0)
