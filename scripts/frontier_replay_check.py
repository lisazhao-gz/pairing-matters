#!/usr/bin/env python3
"""Full-message JSON sensitivity convention for the frontier references.

Requires official submission directories. Uses explicit full-message JSON
character counts and preceding-prefix replay. No downloads or paper edits.
"""
import argparse
import hashlib
import json
from pathlib import Path
from study_data import ROOT

SUBMISSIONS = [('20250524_openhands_claude_4_sonnet', 68, 2.27),
               ('20250807_openhands_gpt5', 70, 0.99)]


def estimate(messages):
    if not isinstance(messages, list):
        raise ValueError('expected an ordered message list')
    prefix = prompt = completion = calls = 0
    for message in messages:
        if not isinstance(message, dict) or 'role' not in message:
            raise ValueError('message missing role')
        size = len(json.dumps(message, ensure_ascii=False))
        if message['role'] == 'assistant':
            calls += 1
            prompt += prefix
            completion += size
        prefix += size
    if not calls:
        raise ValueError('no assistant turns')
    return {'assistant_turns': calls, 'prompt_characters': prompt, 'completion_characters': completion}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiments-root', type=Path, required=True,
                        help='directory containing evaluation/verified')
    parser.add_argument('--output', type=Path, help='optional diagnostic JSON; refuses overwrite')
    args = parser.parse_args()
    task_path = ROOT / 'tasks/instances_100.txt'
    tasks = task_path.read_text().split()
    if not len(tasks) == len(set(tasks)) == 100:
        raise ValueError('expected 100 unique study tasks')
    result = {'status': 'full-message JSON sensitivity diagnostic; study estimates are in tool_inclusive_estimates.json',
              'method': 'len(json.dumps(message, ensure_ascii=False)); preceding prefix at each assistant turn; characters / 4',
              'task_file_sha256': hashlib.sha256(task_path.read_bytes()).hexdigest(), 'submissions': []}
    for name, expected_resolved, text_only_reference in SUBMISSIONS:
        folder = args.experiments_root / 'evaluation/verified' / name
        report = folder / 'results/results.json'
        resolved = set(json.loads(report.read_text())['resolved']) & set(tasks)
        if len(resolved) != expected_resolved:
            raise ValueError(f'outcomes differ from retained reference: {name}')
        data, hashes = [], {'results/results.json': hashlib.sha256(report.read_bytes()).hexdigest()}
        for task in tasks:
            path = folder / 'trajs' / (task + '.json')
            raw = path.read_bytes()
            hashes[f'trajs/{task}.json'] = hashlib.sha256(raw).hexdigest()
            data.append(dict(instance=task, resolved=task in resolved, **estimate(json.loads(raw))))
        total = sum(r['prompt_characters'] + r['completion_characters'] for r in data) / 4
        result['submissions'].append({'submission': name, 'runs': len(data), 'resolved': len(resolved),
            'text_only_M_tokens_per_solve_rounded': text_only_reference,
            'diagnostic_M_tokens_per_solve': total / len(resolved) / 1_000_000,
            'inputs_sha256': hashes, 'per_run': data})
    if args.output:
        with args.output.open('x') as stream:
            json.dump(result, stream, indent=2)
            stream.write('\n')
    for item in result['submissions']:
        print(item['submission'], 'resolved:', item['resolved'],
              'diagnostic M tokens/solve:', item['diagnostic_M_tokens_per_solve'],
              'text-only reference:', item['text_only_M_tokens_per_solve_rounded'])
