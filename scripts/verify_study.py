"""Cross-file checks. Uses only the standard library; no writes or network."""
from collections import Counter, defaultdict
from decimal import Decimal
import gzip
import hashlib
import json
from study_data import AG, MODELS, agreement, integer, keyed, rounded, rows, summarize


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_package_scope(root):
    for relative in ('supplemental',):
        path = root / relative
        # Git does not preserve empty directories; an empty local remnant is fine.
        present = any(path.iterdir()) if path.is_dir() else path.exists()
        require(not present, f'out-of-study records must remain outside the package: {relative}')


def verify(root):
    verify_package_scope(root)
    d = root / 'data'
    tasks = (root / 'tasks/instances_100.txt').read_text().split()
    spares = (root / 'tasks/spares_excluded.txt').read_text().split()
    require(len(tasks) == len(set(tasks)) == 100, '100 unique tasks required')
    require(not set(tasks) & set(spares), 'excluded spares overlap tasks')
    expected = {(m, a, i) for m in MODELS for a in AG for i in tasks}
    matrix = keyed(rows(d / 'solve_matrix_100.csv'))
    runs = keyed(rows(d / 'runs_100.csv'))
    require(set(matrix) == set(runs) == expected, 'run/matrix scope must equal exactly 1,800 study keys')
    for key, row in runs.items():
        require(row['solved'] in ('0', '1') and row['solved'] == matrix[key]['solved'], f'solved mismatch: {key}')
        require(row['in_grid'] == '1', f'incorrect study flag: {key}')
    solved = {k for k in matrix if matrix[k]['solved'] == '1'}
    failed = expected - solved
    require(len(solved) == 700 and len(failed) == 1100, 'expected 700 solved, 1,100 failed')
    print('PASS exact study scope, unique keys and resolution flags (1,800 runs)')

    labels = keyed(rows(d / 'failure_labels_100.csv'))
    require(set(labels) == failed, 'labels must equal failed-run keys exactly')
    for key, row in runs.items():
        cls = labels[key]['cls'] if key in labels else ''
        require(cls in ('', '1', '2', '3', '4', '5'), f'invalid class: {key}')
        require(row['failure_class'] == cls, f'embedded label mismatch: {key}')
    mixes = json.loads((d / 'failure_classes_100.json').read_text())
    require(set(mixes) == {f'{m}/{a}' for m in MODELS for a in AG}, 'class JSON scope mismatch')
    for m in MODELS:
        for a in AG:
            c = Counter(r['cls'] for k, r in labels.items() if k[:2] == (m, a))
            saved = mixes[f'{m}/{a}']
            require(saved['failed'] == sum(c.values()), f'class total mismatch: {m}/{a}')
            require(set(saved['mix']) <= set('12345') and all(saved['mix'].get(k, 0) == c[k] for k in '12345'), f'class mix mismatch: {m}/{a}')
    print('PASS all 1,100 final labels and class summaries agree')

    for m in MODELS:
        for a in AG:
            cell = d / 'cells' / f'{m}__{a}'
            report = json.loads((cell / 'report.json').read_text())
            rlist = report['resolved_ids']
            require(len(rlist) == len(set(rlist)), f'duplicate resolved IDs: {m}/{a}')
            # Original reports can include excluded spares; preserve those records.
            require(set(rlist) & set(tasks) == {k[2] for k in solved if k[:2] == (m, a)}, f'report mismatch: {m}/{a}')
            preds = [json.loads(line) for line in (cell / 'predictions.jsonl').read_text().splitlines() if line.strip()]
            pred_map = keyed(preds, ('instance_id',))
            require(set(pred_map) == {(i,) for i in tasks}, f'prediction scope mismatch: {m}/{a}')
            for i in tasks:
                patch = pred_map[i,].get('model_patch')
                require(isinstance(patch, str), f'missing patch field: {m}/{a}/{i}')
                # The legacy run-metadata flag can be blank or describe the raw
                # patch before source-only filtering. The graded prediction is
                # authoritative; do not reinterpret blank metadata as False.
                require(bool(patch.strip()) or (m, a, i) not in solved, f'empty patch resolved: {m}/{a}/{i}')
    print('PASS grading outcomes and exactly 100 unique predictions per pairing')

    summaries = summarize(list(runs.values()))
    saved_summary = keyed(rows(d / 'cell_summary.csv'), ('model', 'agent'))
    require(set(summaries) == set(saved_summary), 'cell summary scope mismatch')
    for key, computed in summaries.items():
        for field in ('resolved_100', 'graded', 'llm_calls', 'prompt_tok', 'completion_tok', 'total_tok', 'tokens_M', 'tokens_per_solve_M'):
            require(Decimal(saved_summary[key][field]) == computed[field], f'summary mismatch: {key}/{field}')
    print('PASS exact token/call totals, rounded summaries and token arithmetic')

    audit_rows = rows(d / 'dual_audit/audit_records.csv')
    audit = keyed(audit_rows)
    require(set(audit) == failed, 'rating coverage mismatch')
    for key, row in audit.items():
        require(row['final_cls'] == labels[key]['cls'], f'audit final mismatch: {key}')
        require(row['adjudicated'] in ('yes', 'no', 'spot-check'), f'invalid audit status: {key}')
        require((row['adjudicated'] == 'yes') == (row['rating_a'] != row['rating_b']), f'adjudication mismatch: {key}')
        if row['adjudicated'] == 'no':
            require(row['final_cls'] == row['rating_a'], f'unexplained agreed-label change: {key}')
        else:
            require(bool(row['note'].strip()), f'missing decision rationale: {key}')
    stats = agreement(audit_rows)
    saved = json.loads((d / 'dual_audit/agreement.json').read_text())
    require(stats['agree'] == saved['exact_agreement']['agree'] and stats['pairs'] == saved['exact_agreement']['pairs'], 'agreement counts mismatch')
    require(rounded(stats['rate'], 3) == Decimal(str(saved['exact_agreement']['rate'])), 'agreement rate mismatch')
    require(rounded(stats['cohen_kappa'], 3) == Decimal(str(saved['cohen_kappa'])), 'Cohen kappa mismatch')
    method = saved['cohen_kappa_details']
    require(method['weighting'] == 'unweighted' and method['category_order'] == [1, 2, 3, 4, 5], 'kappa method mismatch')
    require(stats['rater_a_counts'] == method['rater_a_counts'] and stats['rater_b_counts'] == method['rater_b_counts'], 'rater marginals mismatch')
    require(rounded(stats['expected_agreement'], 12) == Decimal(str(method['expected_agreement'])), 'expected agreement mismatch')
    require(rounded(stats['cohen_kappa'], 12) == Decimal(str(method['calculated_value'])), 'kappa precision mismatch')
    require(stats['disagreements'] == saved['disagreements_adjudicated'], 'adjudication count mismatch')
    require(sum(r['adjudicated'] == 'spot-check' for r in audit_rows) == saved['spot_check']['overturned'], 'spot-check corrections mismatch')
    print(f"PASS review records: {stats['agree']}/{stats['pairs']} agreement, Cohen kappa={stats['cohen_kappa']:.6f}")

    union = {m: {i for mm, a, i in solved if mm == m} for m in MODELS}
    counts = Counter()
    for (m, a, i), row in labels.items():
        bucket = 'B1 interface' if row['cls'] == '1' else ('B2 capability-ceiling' if i not in union[m] else 'B3 addressable-pairing')
        counts[m, bucket] += 1
    buckets = keyed(rows(d / 'buckets_100.csv'), ('model', 'bucket'))
    require(set(buckets) == set(counts), 'bucket scope mismatch')
    for key, count in counts.items():
        total = sum(1 for m, a, i in failed if m == key[0])
        require(integer(buckets[key]['n']) == count and Decimal(buckets[key]['share']) == rounded(Decimal(count)/total, 3), f'bucket mismatch: {key}')
    never = set(tasks) - set().union(*union.values())
    require(len(never) == 18, 'unexpected never-resolved count')
    for name in ('never_solved_18.txt', 'never_solved_17.txt'):
        ids = (d / name).read_text().split()
        require(len(ids) == len(set(ids)) and set(ids) == never, f'{name} mismatch')
    print('PASS six-harness buckets and never-resolved list (18 tasks)')

    null_rows = 0
    for m in MODELS:
        for a in AG:
            agg = defaultdict(lambda: [0, 0, 0, 0])
            with gzip.open(root / 'telemetry' / f'{m}__{a}' / 'requests.jsonl.gz', 'rt', encoding='utf-8') as stream:
                for line in stream:
                    row = json.loads(line)
                    if row.get('path') == 'normalize':
                        continue
                    parts = row['run_id'].split('/')
                    require(len(parts) >= 2 and parts[1] in tasks, f'unexpected telemetry run: {m}/{a}/{row["run_id"]}')
                    agg[parts[1]][0] += 1
                    if row.get('prompt_tokens') is None or row.get('completion_tokens') is None:
                        null_rows += 1
                    for j, field in enumerate(('prompt_tokens', 'completion_tokens', 'cached_tokens'), 1):
                        # Sum reported usage only. Absent usage remains unknown.
                        value = row.get(field)
                        if value is not None:
                            agg[parts[1]][j] += integer(value)
            require(set(agg) == set(tasks), f'missing telemetry runs: {m}/{a}')
            for i in tasks:
                actual = [integer(runs[m, a, i][k]) for k in ('llm_calls', 'prompt_tok', 'completion_tok', 'cached_tok')]
                require(actual == agg[i], f'telemetry mismatch: {m}/{a}/{i}: {actual} != {agg[i]}')
    print(f'PASS all 1,800 runs reconcile to telemetry ({null_rows} calls have absent prompt/completion usage, not measured zero)')

    from frontier_estimate import validate_packaged
    validate_packaged(root)
    print('PASS frontier per-run arithmetic, input fingerprints and 13-of-18 comparison (raw replay checked separately)')

    manifest = json.loads((root / 'release_manifest.json').read_text())
    from build_release_manifest import release_files
    require(set(manifest['files_sha256']) == {str(p.relative_to(root)) for p in release_files(root)}, 'manifest must cover all shipped files, not only selected hashes')
    for name, digest in manifest['files_sha256'].items():
        require(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, f'release checksum mismatch: {name}')
    require(manifest['scope'] == {'runs': 1800, 'resolved': 700, 'failures': 1100, 'harnesses': 6, 'models': 3, 'tasks': 100}, 'manifest scope mismatch')
    assets = manifest['external_trajectory_assets']
    require({a['name'] for a in assets} == {f'trace-{m}__{a}.jsonl.gz' for m in MODELS for a in AG} and len(assets) == 18, 'trajectory asset scope mismatch')
    require(all(len(a['sha256']) == 64 and a['size'] > 0 for a in assets), 'invalid trajectory asset checksums')
    index = json.loads((root / 'data/trajectories/index.json').read_text())
    indexed = []
    asset_hashes = {a['name']: a['sha256'] for a in assets}
    require(index['runs'] == 1800 and len(index['archives']) == 18, 'trajectory index size mismatch')
    require({c['asset'] for c in index['archives']} == set(asset_hashes), 'trajectory index archive mismatch')
    for cell in index['archives']:
        m, a = cell['model'], cell['agent']
        require(cell['asset'] == f'trace-{m}__{a}.jsonl.gz' and cell['sha256'] == asset_hashes[cell['asset']], 'trajectory index asset hash mismatch')
        require(len(cell['run_ids']) == 100 and len(set(cell['run_ids'])) == 100, 'duplicate or missing trajectory run ID')
        for rid in cell['run_ids']:
            parts = rid.split('/')
            require(len(parts) == 4 and parts[0] == a, 'trajectory run ID format/harness mismatch')
            indexed.append((m, a, parts[1]))
    require(len(indexed) == len(set(indexed)) == 1800 and set(indexed) == set(runs), 'trajectory index differs from final paper run set')
    print('PASS trajectory index: exactly one retained run per paper task/pairing (1,800)')
    print('PASS release checksums (external trajectory assets need separate download/hash verification)')
