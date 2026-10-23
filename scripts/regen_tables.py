#!/usr/bin/env python3
"""Regenerate every number in the paper's data tables and the
failure-profile figure from the released data alone:

  Resolution grid   -- tasks resolved per harness-model pairing (+ union row)
  Failure profiles  -- failure-cause counts by model, by harness, and by
                       pairing (the three panels of the failure figure)
  Cost table        -- median model calls per run and charged tokens per solve

Inputs (all inside this repository):
  data/solve_matrix_100.csv    per-run solved flag
  data/failure_labels_100.csv  per-failure cause label (classes 1..5)
  data/runs_100.csv            per-run metering aggregates

Token ratios are calculated from exact run-level integers, not the rounded
summary table. External frontier estimates are documented separately.

Run:  python3 scripts/regen_tables.py
"""
import csv, os, collections
from decimal import Decimal
from study_data import rows, summarize, rounded, keyed

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
AG = ['opencode', 'openhands', 'mini-swe-agent', 'sweagent', 'acr', 'agentless']
ANAME = {'opencode': 'OpenCode', 'openhands': 'OpenHands',
         'mini-swe-agent': 'mini-SWE-agent', 'sweagent': 'SWE-agent',
         'acr': 'AutoCodeRover', 'agentless': 'Agentless'}
MODELS = ['qwen', 'glm', 'devstral']
MNAME = {'qwen': 'Qwen3-Coder', 'glm': 'GLM-4.7-F', 'devstral': 'Devstral-S'}
CAUSES = [('1', 'Exchange breakdown'), ('2', 'No-progress loop/budget'),
          ('3', 'Fault mislocalization'), ('4', 'Insufficient validation'),
          ('5', 'Wrong/incomplete fix')]

mat = [r for r in csv.DictReader(open(os.path.join(D, 'solve_matrix_100.csv')))
       if r['agent'] in AG]
assert len(mat) == 1800, f'expected 1800 runs, got {len(mat)}'
keyed(mat)  # reject duplicate identities before aggregation

# ---------------- Table III: resolved per pairing ----------------
solved = collections.Counter()
union = collections.defaultdict(set)
for r in mat:
    if r['solved'] == '1':
        solved[(r['model'], r['agent'])] += 1
        union[r['model']].add(r['instance'])
print('== Table III: tasks resolved (of 100) per pairing ==')
print(f'{"Harness":16s}' + ''.join(f'{MNAME[m]:>13s}' for m in MODELS))
for a in AG:
    print(f'{ANAME[a]:16s}' + ''.join(f'{solved[(m, a)]:13d}' for m in MODELS))
print(f'{"Any harness":16s}' + ''.join(f'{len(union[m]):13d}' for m in MODELS))

# -------- Failure profiles: cause counts by model / harness / pairing --------
lab = {(r['model'], r['agent'], r['instance']): r['cls']
       for r in csv.DictReader(open(os.path.join(D, 'failure_labels_100.csv')))
       if r['agent'] in AG}
P = collections.defaultdict(collections.Counter)
nfail = 0
for r in mat:
    if r['solved'] == '1':
        continue
    nfail += 1
    P[(r['model'], r['agent'])][lab[(r['model'], r['agent'], r['instance'])]] += 1
assert nfail == 1100, f"expected 1100 failures, got {nfail}"
hdr = '  '.join(f'{name.split()[0][:6]:>6s}' for _, name in CAUSES) + '       n'
print('\n== Figure 3: failure profiles (panels a-c) ==')
print('-- by model --\n' + ' ' * 26 + hdr)
for m in MODELS:
    c = collections.Counter()
    for a in AG:
        c += P[(m, a)]
    print(f'{MNAME[m]:26s}' + '  '.join(f'{c[k]:6d}' for k, _ in CAUSES)
          + f'  {sum(c.values()):6d}')
print('-- by harness --\n' + ' ' * 26 + hdr)
for a in AG:
    c = collections.Counter()
    for m in MODELS:
        c += P[(m, a)]
    print(f'{ANAME[a]:26s}' + '  '.join(f'{c[k]:6d}' for k, _ in CAUSES)
          + f'  {sum(c.values()):6d}')
print('-- by pairing --\n' + ' ' * 26 + hdr)
for m in MODELS:
    for a in AG:
        c = P[(m, a)]
        print(f'{MNAME[m][:4] + " x " + ANAME[a]:26s}'
              + '  '.join(f'{c[k]:6d}' for k, _ in CAUSES)
              + f'  {sum(c.values()):6d}')

# ---------------- Table V: median calls + tokens per solve ----------------
summary = summarize(rows(os.path.join(D, 'runs_100.csv')))
print('\n== Table V: median calls per run (iters) / tokens per solve (M) ==')
print(f'{"Harness":16s}' + ''.join(f'{MNAME[m]:>16s}' for m in MODELS))
for a in AG:
    row = ''
    for m in MODELS:
        # median of an even count can be x.5; the paper rounds half up
        s = summary[m, a]
        med = int(s['median_calls'])
        row += f'{med:>8d} {str(s["tokens_per_solve_M"]):>7s}'
    print(f'{ANAME[a]:16s}' + row)
agg = ''
for m in MODELS:
    tot = sum(summary[m, a]['total_tok'] for a in AG)
    slv = sum(solved[(m, a)] for a in AG)
    agg += f'{"n/a":>8s} {rounded(Decimal(tot) / slv / 1000000, 1):7.1f}'
print(f'{"Model aggregate":16s}' + agg)
