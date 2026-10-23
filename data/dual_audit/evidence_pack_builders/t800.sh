# EXTRACTED VERBATIM from orchestrator transcript 1141515e-df26-462b-bef4-c0ee870299be.jsonl
# tool_use timestamp 2026-09-19T10:20:37Z — this is the execution record of the historical pack builder, not a reconstruction.

python3 - <<'EOF'
# Build packs v2 for all 800 rows — one pass per cell trace (same builder as tranche 1)
import json, gzip, csv, collections, re, os
TMP='/tmp/anonymous-audit'
sample=json.load(open(f'{TMP}/t800_rows.json'))
gold=json.load(open(f'{TMP}/gold_100.json'))
runs={(r['model'],r['agent'],r['instance']):r for r in csv.DictReader(open('paper1_release/final_100/runs_100.csv'))}
bycell=collections.defaultdict(list)
for r in sample: bycell[(r['model'],r['agent'])].append(r)

def msg_text(m):
    c=m.get('content')
    if isinstance(c,list): c=' '.join(x.get('text','') for x in c if isinstance(x,dict))
    return str(c or '')

packs={}
for (m,a), rws in bycell.items():
    cell=f'{m}__{a}'
    insts={r['instance'] for r in rws}
    preds={}
    for line in open(f'paper1_release/final_100/cells/{cell}/predictions.jsonl'):
        j=json.loads(line)
        if j['instance_id'] in insts: preds[j['instance_id']]=j.get('model_patch','')
    steps=collections.defaultdict(list); fin_req={}; fin_resp={}
    for line in gzip.open(f'paper1_release/final_100/cells/{cell}/trace.jsonl.gz','rt',errors='replace'):
        try: r0=json.loads(line)
        except: continue
        p=r0.get('run_id','').split('/')
        if len(p)<2 or p[1] not in insts: continue
        inst=p[1]
        if r0.get('kind')=='response':
            resp=r0.get('response')
            if isinstance(resp,dict): tc=resp.get('tool_calls'); content=resp.get('content')
            else: tc=None; content=resp
            if tc:
                try:
                    t=tc[0]; nm=t.get('function',{}).get('name','?'); ar=str(t.get('function',{}).get('arguments',''))[:170]
                    steps[inst].append(f"ACT {nm}: {ar}")
                except Exception: steps[inst].append("ACT ?")
            elif isinstance(content,str) and content.strip():
                steps[inst].append("SAY: "+' '.join(content.split())[:240])
            fin_resp[inst]=resp
        elif r0.get('kind')=='request':
            fin_req[inst]=(r0.get('body') or {}).get('messages') or []
    for r in rws:
        inst=r['instance']
        st=steps.get(inst,[])
        sig=collections.Counter(s[:80] for s in st)
        top=[f"{n}x {t}" for t,n in sig.most_common(3) if n>=3]
        trunc=len(st)>55
        body=(st[:10]+[f"[TRUNCATED: {len(st)-50} middle steps omitted — absence of an event here is NOT evidence it did not occur]"]+st[-40:]) if trunc else st
        fin=[]
        for mm in fin_req.get(inst,[])[-3:]:
            fin.append({'role':mm.get('role'),'text':msg_text(mm)[:4000]})
        fr=fin_resp.get(inst)
        if isinstance(fr,dict):
            e={'role':'assistant(final response)','text':(fr.get('content') or '')[:4000]}
            if fr.get('tool_calls'): e['tool_calls']=str(fr['tool_calls'])[:1500]
            fin.append(e)
        elif isinstance(fr,str): fin.append({'role':'assistant(final response)','text':fr[:4000]})
        patch=preds.get(inst,'')
        pfiles=sorted(set(re.findall(r'^diff --git a/(\S+)', patch, re.M)))
        rr=runs.get((m,a,inst),{})
        packs[r['tid']]=dict(tid=r['tid'], model=m, agent=a, task=inst,
            record_pointer=f"paper1_release/final_100/cells/{cell}/",
            harness_type=('fixed pipeline (no submit action exists; final-stage output = finalized attempt)' if a in ('agentless','acr') else 'model-directed loop (has a finish/submit mechanism)'),
            problem=gold[inst]['problem'],
            termination_facts=dict(model_calls=rr.get('llm_calls','(not metered)'), wall_clock_s=rr.get('wall_clock_s','?'),
                output_truncations=rr.get('truncations','?'), completion_tokens=rr.get('completion_tok','?'),
                budget_262144_hit='yes' if (rr.get('completion_tok') and float(rr['completion_tok'] or 0)>=262144) else 'no',
                patch_nonempty_flag=rr.get('patch_nonempty','?')),
            indicators=dict(repeated_signatures=top or ['none >=3x'],
                patch_gold_file_overlap=sorted(set(pfiles)&set(gold[inst]['gold_files'])) or 'NONE',
                patch_files=pfiles or 'NONE — patch text below is authoritative',
                gold_files=gold[inst]['gold_files']),
            trajectory=body, trajectory_truncated=trunc, final_exchange_verbatim=fin,
            final_patch=patch[:3000] if patch.strip() else '(patch text EMPTY in predictions file — treat per rubric class-3 evidence rule)',
            grading='failed (later benchmark grading; per rubric, grader failure alone never establishes class 4)')
    print(cell, 'done', len(rws))
order=sorted(packs)
# blocks b6..b19: 13 blocks of 60 + final block of 20; groups of 6
import math
bi=6; idx=0
while idx<len(order):
    blk=order[idx:idx+60]
    for g in range(0, len(blk), 6):
        grp=[packs[t] for t in blk[g:g+6]]
        json.dump(grp, open(f'{TMP}/t300_groups/b{bi}_g{g//6}.json','w'), indent=1)
    json.dump([packs[t] for t in blk], open(f'{TMP}/t800_packs_block{bi}.json','w'), indent=1)
    idx+=60; bi+=1
import statistics as stt
sz=[len(json.dumps(p)) for p in packs.values()]
print('packs:',len(packs),'median chars:',int(stt.median(sz)),'| zero-step:',sum(1 for p in packs.values() if not p['trajectory']),'| blocks: b6..b'+str(bi-1))
EOF