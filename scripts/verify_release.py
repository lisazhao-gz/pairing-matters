#!/usr/bin/env python3
"""Read-only integrity gate for the current study release."""
import argparse
from pathlib import Path
from study_data import ROOT
from verify_study import verify

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    try:
        verify(args.root)
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(f'FAIL: {exc}')
    print('RESULT: ALL CHECKS PASSED')
