"""Shared, dependency-free calculations for the six-harness paper dataset.

This module never writes input files. Integer token totals are authoritative;
rounding is applied only for presentation. Missing measurements are errors,
not zeros. Request-level null usage is documented separately from totals.
"""
import csv
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
AG = ['opencode', 'openhands', 'mini-swe-agent', 'sweagent', 'acr', 'agentless']
MODELS = ['qwen', 'glm', 'devstral']
KEY = ('model', 'agent', 'instance')


def rows(path):
    with open(path, newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def keyed(records, fields=KEY):
    result = {}
    for row in records:
        key = tuple(row[f] for f in fields)
        if key in result:
            raise ValueError(f'duplicate key: {key}')
        result[key] = row
    return result


def integer(value):
    if value is None or value == '':
        raise ValueError('missing integer measurement')
    number = int(value)
    if number < 0:
        raise ValueError(f'negative measurement: {value}')
    return number


def rounded(value, places=0):
    return Decimal(str(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def summarize(records):
    keyed(records)
    cells = defaultdict(list)
    for row in records:
        if row['model'] not in MODELS or row['agent'] not in AG or row['in_grid'] != '1':
            raise ValueError(f'out-of-study row: {tuple(row[k] for k in KEY)}')
        if row['solved'] not in ('0', '1'):
            raise ValueError('solved must be 0 or 1')
        if integer(row['prompt_tok']) + integer(row['completion_tok']) != integer(row['total_tok']):
            raise ValueError(f'token sum mismatch: {tuple(row[k] for k in KEY)}')
        cells[(row['model'], row['agent'])].append(row)
    result = {}
    for key, group in cells.items():
        total = sum(integer(r['total_tok']) for r in group)
        resolved = sum(integer(r['solved']) for r in group)
        result[key] = {
            'resolved_100': resolved, 'graded': len(group),
            'llm_calls': sum(integer(r['llm_calls']) for r in group),
            'prompt_tok': sum(integer(r['prompt_tok']) for r in group),
            'completion_tok': sum(integer(r['completion_tok']) for r in group),
            'total_tok': total,
            'tokens_M': rounded(Decimal(total) / 1_000_000),
            'tokens_per_solve_M': rounded(Decimal(total) / resolved / 1_000_000, 1) if resolved else None,
            'median_calls': rounded(median(integer(r['llm_calls']) for r in group)),
        }
    return result


def agreement(records):
    """Unweighted Cohen's kappa for completed pre-adjudication labels 1..5."""
    keyed(records)
    matrix = [[0] * 5 for _ in range(5)]
    for row in records:
        a, b = int(row['rating_a']), int(row['rating_b'])
        if a not in range(1, 6) or b not in range(1, 6):
            raise ValueError('ratings must be completed classes 1..5')
        matrix[a - 1][b - 1] += 1
    n = len(records)
    if not n:
        raise ValueError('no rating pairs')
    agree = sum(matrix[i][i] for i in range(5))
    po = agree / n
    # Cohen (1960): expected agreement uses each rater's own marginals.
    counts_a = [sum(row) for row in matrix]
    counts_b = [sum(matrix[i][j] for i in range(5)) for j in range(5)]
    expected_numerator = sum(a * b for a, b in zip(counts_a, counts_b))
    if expected_numerator == n * n:
        raise ValueError("Cohen's kappa is undefined when expected agreement is one")
    pe = expected_numerator / (n * n)
    kappa = (agree * n - expected_numerator) / (n * n - expected_numerator)
    return {'pairs': n, 'agree': agree, 'rate': po, 'cohen_kappa': kappa,
            'expected_agreement': pe, 'rater_a_counts': counts_a, 'rater_b_counts': counts_b,
            'disagreements': n-agree, 'matrix_a_by_b': matrix}
