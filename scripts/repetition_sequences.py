#!/usr/bin/env python3
"""Count runs that contain a long sequence of identical consecutive tool calls.

A run contains a repetition sequence when at least THRESHOLD consecutive model
replies, in the recorded order of the run, carry the same non-empty list of
tool calls. Tool names and argument strings are compared exactly. A reply
without a tool call ends a sequence; a call without a recorded response is
skipped.

Without arguments the script summarises the packaged per-run values in
data/repetition_sequences_100.csv. With --traces DIR it recomputes them from
the downloaded trajectory archives (trace-<model>__<harness>.jsonl.gz, see
data/trajectories/README.md) and compares them with the packaged file;
--write replaces the packaged file with the recomputed values.
"""
import argparse
import csv
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from study_data import ROOT, keyed, rows

THRESHOLD = 20
PAIRINGS = [('qwen', 'sweagent'), ('qwen', 'openhands'), ('qwen', 'mini-swe-agent'),
            ('qwen', 'opencode'), ('glm', 'sweagent'), ('devstral', 'sweagent')]
FIELDS = ['model', 'agent', 'instance', 'replies', 'longest_identical_run']
PACKAGED = 'data/repetition_sequences_100.csv'


def signature(response):
    """Return the tool-call list of one recorded reply.

    None means that no response was recorded; an empty tuple means a reply
    without a tool call.
    """
    if isinstance(response, str):
        try:
            response = json.loads(response)
        except ValueError:
            return ()
    if not isinstance(response, dict):
        return None
    calls = response.get('tool_calls') or []
    return tuple((c['function']['name'], c['function']['arguments']) for c in calls)


def longest_run(signatures):
    """Length of the longest run of identical, non-empty consecutive entries."""
    best = current = 0
    previous = None
    for item in signatures:
        if item is None:
            continue
        current = current + 1 if (item and item == previous) else 1
        best = max(best, current)
        previous = item
    return best


def scan_archive(path):
    """Return {instance: (replies, longest identical run)} for one archive."""
    state = {}
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line)
            if record.get('kind') != 'response':
                continue
            item = signature(record.get('response'))
            if item is None:
                continue
            digest = hashlib.sha256(repr(item).encode('utf-8')).digest() if item else b''
            run = state.setdefault(record['run_id'], [0, 0, 0, None])
            run[0] += 1
            run[2] = run[2] + 1 if (digest and digest == run[3]) else 1
            run[1] = max(run[1], run[2])
            run[3] = digest
    result = {}
    for run_id, (replies, best, _, _) in state.items():
        instance = run_id.split('/')[1]
        if instance in result:
            raise ValueError(f'more than one run for {instance} in {path.name}')
        result[instance] = (replies, best)
    return result


def recompute(traces, pairings):
    paths = [traces / f'trace-{m}__{a}.jsonl.gz' for m, a in pairings]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise ValueError('missing archives: ' + ', '.join(missing))
    with ProcessPoolExecutor() as pool:
        scanned = list(pool.map(scan_archive, paths))
    table = []
    for (model, agent), runs in zip(pairings, scanned):
        if len(runs) != 100:
            raise ValueError(f'{model} x {agent}: {len(runs)} runs, expected 100')
        for instance in sorted(runs):
            replies, best = runs[instance]
            table.append({'model': model, 'agent': agent, 'instance': instance,
                          'replies': str(replies), 'longest_identical_run': str(best)})
    return table


def summarise(table, root, threshold=THRESHOLD):
    """Per pairing: runs with a sequence, and resolved runs with and without one."""
    solved = keyed(rows(root / 'data/solve_matrix_100.csv'))
    summary = {}
    for row in table:
        key = (row['model'], row['agent'])
        entry = summary.setdefault(key, {'runs': 0, 'with': 0, 'resolved_with': 0, 'resolved_without': 0})
        has = int(row['longest_identical_run']) >= threshold
        ok = solved[(row['model'], row['agent'], row['instance'])]['solved'] == '1'
        entry['runs'] += 1
        entry['with'] += has
        entry['resolved_with'] += has and ok
        entry['resolved_without'] += (not has) and ok
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--traces', type=Path, help='directory holding the downloaded trace-*.jsonl.gz archives')
    parser.add_argument('--write', action='store_true', help='replace the packaged file with the recomputed values')
    args = parser.parse_args()
    packaged = args.root / PACKAGED
    if args.traces:
        table = recompute(args.traces, PAIRINGS)
        if args.write:
            with open(packaged, 'w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator='\n')
                writer.writeheader()
                writer.writerows(table)
            print('Written:', PACKAGED)
        elif table != rows(packaged):
            raise SystemExit('FAIL: recomputed values differ from ' + PACKAGED)
        else:
            print('Recomputed values equal', PACKAGED)
    else:
        table = rows(packaged)
    print(f'Runs with at least {THRESHOLD} identical consecutive tool calls:')
    for (model, agent), e in summarise(table, args.root).items():
        print(f"  {model:8s} {agent:15s} {e['with']:3d} of {e['runs']}"
              f" | resolved: {e['resolved_with']} of {e['with']} with a sequence,"
              f" {e['resolved_without']} of {e['runs'] - e['with']} without")
