#!/usr/bin/env python3
"""Compare three frontier token-counting conventions on identical inputs.

Uses the same 100 task-matched trajectories for each official submission,
with preceding-content replay and four characters per estimated token.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

SUBMISSIONS = [
    ('20250524_openhands_claude_4_sonnet', 68, 2.27),
    ('20250807_openhands_gpt5', 70, 0.99),
]
METHODS = ('text_only', 'text_plus_tool_functions', 'full_message_json')


def text_size(message):
    content = message.get('content')
    if content is None:
        return 0
    if isinstance(content, str):
        return len(content)
    if not isinstance(content, list):
        raise ValueError('Unexpected content representation')
    for block in content:
        if not isinstance(block, dict) or block.get('type') != 'text':
            raise ValueError('Non-text content requires a separate explicit rule')
        if not isinstance(block.get('text'), str):
            raise ValueError('Text block without string text')
    return sum(len(block['text']) for block in content)


def estimate(messages):
    prefix = dict.fromkeys(METHODS, 0)
    totals = {name: {'prompt_characters': 0, 'completion_characters': 0}
              for name in METHODS}
    assistants = empty = 0
    for message in messages:
        text = text_size(message)
        functions = 0
        for call in message.get('tool_calls') or []:
            function = call['function']
            if not all(isinstance(function[k], str) for k in ('name', 'arguments')):
                raise ValueError('Unexpected tool function representation')
            functions += len(function['name']) + len(function['arguments'])
        sizes = {'text_only': text,
                 'text_plus_tool_functions': text + functions,
                 'full_message_json': len(json.dumps(message, ensure_ascii=False))}
        if message['role'] == 'assistant':
            assistants += 1
            empty += text == 0
            for name in METHODS:
                totals[name]['prompt_characters'] += prefix[name]
                totals[name]['completion_characters'] += sizes[name]
        for name in METHODS:
            prefix[name] += sizes[name]
    return {'assistant_messages': assistants, 'assistant_empty_text': empty,
            'methods': totals}


def review(experiments, artifact):
    task_path = artifact / 'tasks/instances_100.txt'
    tasks = task_path.read_text().split()
    assert len(tasks) == len(set(tasks)) == 100
    # JSON counts in the retained diagnostic: compare identities/hashes, not values.
    previous = json.loads((artifact / 'data/frontier/diagnostic_replay_2026-09-29.json').read_text())
    previous = {r['submission']: r for r in previous['submissions']}
    assert hashlib.sha256(task_path.read_bytes()).hexdigest() == json.loads(
        (artifact / 'data/frontier/diagnostic_replay_2026-09-29.json').read_text())['task_file_sha256']
    out = {'status': 'counting-convention sensitivity analysis; study estimator is text_plus_tool_functions',
           'method': 'preceding-prefix replay at every assistant turn; characters / 4',
           'task_file_sha256': hashlib.sha256(task_path.read_bytes()).hexdigest(),
           'submissions': []}
    for name, expected_resolved, text_only_reference in SUBMISSIONS:
        folder = experiments / 'evaluation/verified' / name
        report = folder / 'results/results.json'
        hashes = {'results/results.json': hashlib.sha256(report.read_bytes()).hexdigest()}
        resolved = set(json.loads(report.read_text())['resolved']) & set(tasks)
        assert len(resolved) == expected_resolved
        per_run = []
        for task in tasks:
            relative = f'trajs/{task}.json'
            raw = (folder / relative).read_bytes()
            hashes[relative] = hashlib.sha256(raw).hexdigest()
            per_run.append({'instance': task, **estimate(json.loads(raw))})
        assert hashes == previous[name]['inputs_sha256'], 'Source files changed'
        aggregate = {}
        for method in METHODS:
            prompt = sum(r['methods'][method]['prompt_characters'] for r in per_run)
            completion = sum(r['methods'][method]['completion_characters'] for r in per_run)
            aggregate[method] = {'prompt_characters': prompt, 'completion_characters': completion,
                                 'M_tokens_per_solve': (prompt + completion) / 4 / len(resolved) / 1e6}
        assert round(aggregate['text_only']['M_tokens_per_solve'], 2) == text_only_reference
        out['submissions'].append({'submission': name, 'runs': 100,
            'resolved': len(resolved), 'text_only_M_tokens_per_solve_rounded': text_only_reference,
            'input_hashes_match_source_fingerprints': True,
            'assistant_messages': sum(r['assistant_messages'] for r in per_run),
            'assistant_empty_text': sum(r['assistant_empty_text'] for r in per_run),
            'methods': aggregate, 'inputs_sha256': hashes, 'per_run': per_run})
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiments-root', type=Path, required=True)
    parser.add_argument('--artifact-root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = review(args.experiments_root, args.artifact_root)
    if args.output:
        with args.output.open('x') as stream:
            json.dump(result, stream, indent=2)
            stream.write('\n')
    for item in result['submissions']:
        print(item['submission'], 'resolved:', item['resolved'],
              {k: round(v['M_tokens_per_solve'], 9) for k, v in item['methods'].items()})
