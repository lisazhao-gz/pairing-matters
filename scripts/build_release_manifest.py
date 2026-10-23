#!/usr/bin/env python3
"""Explicitly rebuild file hashes; never run automatically in verification.

Retains external asset metadata in the existing manifest. Bootstrap by
passing --assets-json with a GitHub release API response containing assets.
The ignored local-only screening list, figure exports, history archive and
internal release-change notes are not part of the release manifest.
"""
import argparse
import hashlib
import json
from pathlib import Path
from study_data import ROOT


def release_files(root):
    return sorted(p for p in root.rglob('*') if p.is_file()
                  and not any(x in ('.git', '__pycache__') for x in p.relative_to(root).parts)
                  and p.name not in ('release_manifest.json', '.DS_Store')
                  and p.relative_to(root).as_posix() not in ('configs/broken_tasks.txt', 'RELEASE_NOTES_2026-09-29.md')
                  and p.relative_to(root).parts[0] not in ('figures', 'history')
                  and p.suffix != '.pyc')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--assets-json', type=Path)
    args = parser.parse_args()
    path = args.root / 'release_manifest.json'
    if args.assets_json:
        source = json.loads(args.assets_json.read_text())
        assets = [{
            'name': a['name'], 'size': a['size'], 'sha256': a['digest'].removeprefix('sha256:'),
            'url': a.get('browser_download_url'),
        } for a in source['assets'] if a['name'].startswith('trace-')]
    else:
        assets = json.loads(path.read_text())['external_trajectory_assets']
    if len(assets) != 18 or len({a['name'] for a in assets}) != 18:
        raise ValueError('exactly 18 distinct trajectory assets required')
    for asset in assets:
        asset['url'] = 'https://doi.org/10.6084/m9.figshare.34744362'
        asset['availability'] = 'separate file in the Figshare artifact record; select by name'
    result = {
        'schema_version': 1,
        'reconciliation_date': '2026-09-29',
        'baseline_commit': None,
        'provenance': 'Prepared from the checksummed artifact snapshot reviewed on 2026-10-22; empirical files and trajectory hashes unchanged.',
        'artifact_doi': '10.6084/m9.figshare.34744362',
        'release_version': '1.0.0',
        'status': 'public-release package; trajectory archives are separate files in the same Figshare record',
        'scope': {'runs': 1800, 'resolved': 700, 'failures': 1100, 'harnesses': 6, 'models': 3, 'tasks': 100},
        'external_trajectory_assets': assets,
        'files_sha256': {str(p.relative_to(args.root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in release_files(args.root)},
    }
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print('Manifest written:', len(result['files_sha256']), 'local files and 18 external trajectory assets.')
