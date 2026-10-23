#!/usr/bin/env python3
"""Rebuild cell_summary.csv from run records, preserving notes.

Default is read-only. --write updates only the derived summary and backs up
the old bytes in history/summary_refresh/<sha256>/cell_summary.csv first.
These backups are local-only, ignored by Git and excluded from the release.
"""
import argparse
import csv
import hashlib
import io
from pathlib import Path
from study_data import ROOT, keyed, rows, summarize


def render(root):
    path = root / 'data/cell_summary.csv'
    old = rows(path)
    keyed(old, ('model', 'agent'))
    new = summarize(rows(root / 'data/runs_100.csv'))
    if set(new) != {(r['model'], r['agent']) for r in old}:
        raise ValueError('summary and run-record pairing scopes differ')
    fields = list(old[0])
    for field in ('prompt_tok', 'completion_tok', 'total_tok'):
        if field not in fields:
            fields.append(field)
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator='\r\n')
    writer.writeheader()
    for row in old:
        values = new[(row['model'], row['agent'])]
        writer.writerow({field: values.get(field, row.get(field, '')) for field in fields})
    return buf.getvalue().encode()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    result = render(args.root)
    path = args.root / 'data/cell_summary.csv'
    previous = path.read_bytes()
    if previous == result:
        print('Summary already current.')
    elif not args.write:
        print(result.decode(), end='')
        print('Preview only; use --write to save after an automatic backup.')
    else:
        backup = args.root / 'history/summary_refresh' / hashlib.sha256(previous).hexdigest() / path.name
        backup.parent.mkdir(parents=True, exist_ok=True)
        if backup.exists() and backup.read_bytes() != previous:
            raise ValueError('backup collision')
        backup.write_bytes(previous)
        path.write_bytes(result)
        print('Summary updated; original preserved at', backup.relative_to(args.root))
