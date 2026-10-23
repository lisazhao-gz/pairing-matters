#!/usr/bin/env python3
"""Reproduce the study's tool-inclusive frontier estimates (no API calls).

Count Unicode characters in message text and tool function names/argument
strings. At each assistant message, count its content as completion and all
preceding counted content as prompt. Divide by four. This is a logged-content
estimate, not provider-reported usage or billing.
"""
import argparse
import hashlib
import json
from pathlib import Path

from study_data import ROOT, rows, summarize

METHOD = 'text-plus-tool-functions-full-replay-v1'
SUBMISSIONS = (
    ('20250524_openhands_claude_4_sonnet', 'Claude 4 Sonnet', 68),
    ('20250807_openhands_gpt5', 'GPT-5', 70),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def message_characters(message):
    if not isinstance(message, dict) or message.get('role') not in (
            'system', 'developer', 'user', 'assistant', 'tool', 'function'):
        raise ValueError('unknown message role/representation')
    content = message.get('content')
    if content is None:
        size = 0
    elif isinstance(content, str):
        size = len(content)
    elif isinstance(content, list):
        size = 0
        for block in content:
            if (not isinstance(block, dict) or block.get('type') != 'text'
                    or not isinstance(block.get('text'), str)):
                raise ValueError('non-text content needs an explicit counting rule')
            size += len(block['text'])
    else:
        raise ValueError('unknown message content representation')
    calls = message.get('tool_calls') or []
    if not isinstance(calls, list):
        raise ValueError('tool_calls must be a list')
    for call in calls:
        if not isinstance(call, dict) or call.get('type') != 'function':
            raise ValueError('unknown tool-call representation')
        function = call.get('function')
        if not isinstance(function, dict) or not all(
                isinstance(function.get(k), str) for k in ('name', 'arguments')):
            raise ValueError('tool function name/arguments must be strings')
        size += len(function['name']) + len(function['arguments'])
    return size


def estimate(messages):
    if not isinstance(messages, list):
        raise ValueError('expected an ordered message list')
    prefix = prompt = completion = turns = 0
    for message in messages:
        size = message_characters(message)
        if message['role'] == 'assistant':
            turns += 1
            prompt += prefix  # Current assistant content is not its own prompt.
            completion += size
        prefix += size
    if not turns:
        raise ValueError('no assistant messages')
    return dict(assistant_turns=turns, prompt_characters=prompt,
                completion_characters=completion,
                estimated_prompt_tokens=prompt / 4,
                estimated_completion_tokens=completion / 4,
                estimated_total_tokens=(prompt + completion) / 4)


def aggregate(per_run):
    if len({r['instance'] for r in per_run}) != len(per_run):
        raise ValueError('duplicate frontier task')
    resolved = sum(r['resolved'] for r in per_run)
    if not resolved:
        raise ValueError('no resolved tasks')
    prompt = sum(r['prompt_characters'] for r in per_run)
    completion = sum(r['completion_characters'] for r in per_run)
    return dict(runs=len(per_run), resolved=resolved,
                prompt_characters=prompt, completion_characters=completion,
                estimated_prompt_tokens=prompt / 4,
                estimated_completion_tokens=completion / 4,
                estimated_total_tokens=(prompt + completion) / 4,
                estimated_M_tokens_per_solve=(prompt + completion) / 4 / resolved / 1e6)


def build(experiments_root, artifact_root=ROOT):
    task_path = artifact_root / 'tasks/instances_100.txt'
    tasks = task_path.read_text().split()
    if len(tasks) != 100 or len(set(tasks)) != 100:
        raise ValueError('expected 100 unique study tasks')
    # Pin raw inputs to the packaged source fingerprints.
    previous = json.loads((artifact_root / 'data/frontier/diagnostic_replay_2026-09-29.json').read_text())
    if digest(task_path) != previous['task_file_sha256']:
        raise ValueError('task input hash changed')
    pinned = {r['submission']: r['inputs_sha256'] for r in previous['submissions']}
    result = dict(schema_version=1, method=METHOD, characters_per_token=4,
                  task_file_sha256=digest(task_path),
                  status='approved logged-content estimate; not provider usage or monetary cost',
                  submissions=[])
    for submission, model, expected in SUBMISSIONS:
        folder = experiments_root / 'evaluation/verified' / submission
        report = folder / 'results/results.json'
        resolved = set(json.loads(report.read_text())['resolved']) & set(tasks)
        hashes = {'results/results.json': digest(report)}
        per_run = []
        for task in tasks:
            relative = f'trajs/{task}.json'
            path = folder / relative
            hashes[relative] = digest(path)
            per_run.append(dict(instance=task, resolved=task in resolved,
                                **estimate(json.loads(path.read_text()))))
        if hashes != pinned[submission]:
            raise ValueError(f'raw input hashes changed: {submission}')
        summary = aggregate(per_run)
        if summary['resolved'] != expected:
            raise ValueError('frontier resolution count changed')
        result['submissions'].append(dict(submission=submission, model=model,
            source_url=f'https://github.com/SWE-bench/experiments/tree/main/evaluation/verified/{submission}',
            **summary, inputs_sha256=hashes, per_run=per_run))
    return result


def validate_packaged(root=ROOT):
    result = json.loads((root / 'data/frontier/tool_inclusive_estimates.json').read_text())
    if result['method'] != METHOD or result['characters_per_token'] != 4:
        raise ValueError('unexpected frontier counting method')
    tasks = set((root / 'tasks/instances_100.txt').read_text().split())
    previous = json.loads((root / 'data/frontier/diagnostic_replay_2026-09-29.json').read_text())
    if result['task_file_sha256'] != digest(root / 'tasks/instances_100.txt'):
        raise ValueError('frontier task hash mismatch')
    pinned = {r['submission']: r['inputs_sha256'] for r in previous['submissions']}
    if [r['submission'] for r in result['submissions']] != [s[0] for s in SUBMISSIONS]:
        raise ValueError('frontier submission set mismatch')
    for item, (submission, model, expected) in zip(result['submissions'], SUBMISSIONS):
        if item['model'] != model or item['inputs_sha256'] != pinned[submission]:
            raise ValueError('frontier source identity/hash mismatch')
        if len(item['per_run']) != 100 or {r['instance'] for r in item['per_run']} != tasks:
            raise ValueError('frontier run scope mismatch')
        for row in item['per_run']:
            if type(row['resolved']) is not bool or row['assistant_turns'] < 1:
                raise ValueError('invalid frontier row')
            for field in ('prompt_characters', 'completion_characters'):
                if type(row[field]) is not int or row[field] < 0:
                    raise ValueError('invalid frontier character count')
            for field in ('prompt', 'completion'):
                if row[f'estimated_{field}_tokens'] != row[f'{field}_characters'] / 4:
                    raise ValueError('frontier per-run token conversion mismatch')
            if row['estimated_total_tokens'] != (row['prompt_characters'] + row['completion_characters']) / 4:
                raise ValueError('frontier per-run total mismatch')
        for field, value in aggregate(item['per_run']).items():
            if item[field] != value:
                raise ValueError(f'frontier aggregate mismatch: {field}')
        if item['resolved'] != expected:
            raise ValueError('frontier resolution mismatch')
    cells = summarize(rows(root / 'data/runs_100.csv'))
    threshold = max(r['estimated_M_tokens_per_solve'] for r in result['submissions'])
    count = sum(float(s['total_tok']) / s['resolved_100'] / 1e6 > threshold for s in cells.values())
    if count != 13:
        raise ValueError(f'frontier comparison changed: {count} of 18')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiments-root', type=Path,
                        help='official experiments checkout containing evaluation/verified')
    parser.add_argument('--output', type=Path, help='write estimates to a new JSON file; refuses overwrite')
    parser.add_argument('--verify', action='store_true', help='verify shipped estimates against raw inputs')
    args = parser.parse_args()
    if args.experiments_root:
        result = build(args.experiments_root)
        if args.verify and result != validate_packaged():
            raise SystemExit('FAIL: raw-input regeneration differs from shipped estimates')
    elif args.output or args.verify:
        parser.error('--output/--verify require --experiments-root')
    else:
        result = validate_packaged()
    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False)
            stream.write('\n')
    for item in result['submissions']:
        print(item['model'], f"{item['resolved']}/100 resolved;",
              f"{item['estimated_M_tokens_per_solve']:.9f}M estimated tokens/solve")
    print('13/18 local pairings exceed both frontier estimates.')
