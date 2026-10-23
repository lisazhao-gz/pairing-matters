#!/usr/bin/env python3
"""Assemble one tranche-2 block: agreement, adjudication packets, enrichment packs.
Usage: python3 assemble_block.py <block_no>
Block b covers tids 300+(b-6)*60 .. min(start+60, 1100)-1; groups of 6.
"""
import json, os, gzip, sys, collections

TMP = '/tmp/anonymous-audit'
B = int(sys.argv[1])
start = 300 + (B - 6) * 60
end = min(start + 60, 1100)
ngroups = (end - start + 5) // 6
rows = {r['tid']: r for r in json.load(open(f'{TMP}/t800_rows.json'))}


def load(rater):
    out = {}
    for g in range(ngroups):
        p = f'{TMP}/t300_ratings/{rater}_b{B}_g{g}.json'
        if not os.path.exists(p):
            print('MISSING', p)
            continue
        d = json.load(open(p))
        items = []
        if isinstance(d, dict):
            items = d['ratings'] if 'ratings' in d else [(k, v) for k, v in d.items()]
        else:
            for e in d:
                if isinstance(e, dict) and 'tid' in e:
                    items.append(e)
                elif isinstance(e, dict) and len(e) == 1:
                    k, v = next(iter(e.items()))
                    items.append((k, v))
        for it in items:
            if isinstance(it, tuple):
                k, v = it
                if isinstance(v, dict):
                    v = dict(v)
                    v['tid'] = int(k)
                    out[int(k)] = v
            elif isinstance(it, dict) and 'tid' in it:
                out[int(it['tid'])] = it
    return out


A = load('A'); Bd = load('B')
print(f'block{B} coverage A:{len(A)} B:{len(Bd)} (expect {end-start})')
agree = dis = 0
dislist = []
absts = []
for tid in range(start, end):
    ca, cb = A.get(tid, {}).get('cls'), Bd.get(tid, {}).get('cls')
    if ca == 0:
        absts.append(('A', tid))
    if cb == 0:
        absts.append(('B', tid))
    if ca in (None, 0) or cb in (None, 0):
        continue
    if ca == cb:
        agree += 1
    else:
        dis += 1
        dislist.append(tid)
print(f'block{B} agreement: {agree}/{agree+dis} = {agree/max(1,agree+dis):.2f}')
print(f'block{B} disagreements:', dislist)
print(f'block{B} abstentions:', absts)
json.dump({'A': {str(k): v for k, v in A.items()}, 'B': {str(k): v for k, v in Bd.items()},
           'disagreements': dislist, 'abstentions': absts},
          open(f'{TMP}/t800_block{B}_assembled.json', 'w'), indent=1)

packs = {p['tid']: p for p in json.load(open(f'{TMP}/t800_packs_block{B}.json'))}
adj = [{'tid': t, 'pack': packs[t],
        'raterA': {'cls': A[t]['cls'], 'evidence': A[t].get('evidence', '')},
        'raterB': {'cls': Bd[t]['cls'], 'evidence': Bd[t].get('evidence', '')}} for t in dislist]
n = (len(adj) + 4) // 5
for i in range(n):
    json.dump(adj[i*5:(i+1)*5], open(f'{TMP}/t800_adj_b{B}_p{i}.json', 'w'), indent=1)
print(f'block{B} adjudication packet files: {n}',
      '| sizes:', [min(5, len(adj) - i*5) for i in range(n)])

for who, tid in absts:
    r = rows[tid]; m, a, inst = r['model'], r['agent'], r['instance']
    cell = f'{m}__{a}'; pred = ''
    for line in open(f'paper1_release/final_100/cells/{cell}/predictions.jsonl'):
        j = json.loads(line)
        if j['instance_id'] == inst:
            pred = j.get('model_patch', '')
    cfg = None
    for line in gzip.open(f'paper1_release/final_100/cells/{cell}/trace.jsonl.gz', 'rt', errors='replace'):
        if f'/{inst}/' in line[:400]:
            try:
                rid = json.loads(line).get('run_id', '')
            except Exception:
                continue
            if rid:
                cfg = rid.split('/')[-1]
                break
    meta = None
    if cfg and os.path.exists(f'results_box_backup/{a}__{cfg}/run_meta.jsonl'):
        for line in open(f'results_box_backup/{a}__{cfg}/run_meta.jsonl', errors='replace'):
            try:
                j = json.loads(line)
            except Exception:
                continue
            if j.get('instance_id') == inst:
                meta = j
    p = dict(packs[tid])
    p['ENRICHMENT'] = {'authoritative_patch_check': f'predictions.jsonl model_patch length = {len(pred)} chars — the graded artifact of record; empty means the run truly submitted nothing',
                       'run_meta': meta or f'(no run_meta row; cfg={cfg})'}
    json.dump(p, open(f'{TMP}/t800_enriched_{tid}.json', 'w'), indent=1)
    print('enriched', tid, who, m, a, inst, 'patch:', len(pred), 'meta:', bool(meta))
