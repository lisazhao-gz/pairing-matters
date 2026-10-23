"""Prove the gate rejects corrupt copies without modifying released data."""
import contextlib
import csv
import io
from pathlib import Path
import shutil
import tempfile
import unittest
from study_data import ROOT
from verify_study import verify, verify_package_scope
from build_release_manifest import release_files


class ReleaseGateTests(unittest.TestCase):
    def test_local_release_notes_are_not_in_release_manifest(self):
        with tempfile.TemporaryDirectory(prefix='local-release-notes-test-') as temp:
            root = Path(temp)
            (root / 'RELEASE_NOTES_2026-09-29.md').write_text('local-only change record\n')
            (root / 'README.md').write_text('retained documentation\n')
            self.assertEqual([str(p.relative_to(root)) for p in release_files(root)],
                             ['README.md'])

    def test_local_history_is_not_in_release_manifest(self):
        with tempfile.TemporaryDirectory(prefix='local-history-test-') as temp:
            root = Path(temp)
            (root / 'history/pre_reconciliation_2026-09-29/data').mkdir(parents=True)
            (root / 'history/README.md').write_text('local-only history\n')
            (root / 'history/pre_reconciliation_2026-09-29/data/runs_100.csv').write_text('old records\n')
            (root / 'README.md').write_text('current documentation\n')
            verify_package_scope(root)
            self.assertEqual([str(p.relative_to(root)) for p in release_files(root)],
                             ['README.md'])

    def test_local_figure_exports_are_not_in_release_manifest(self):
        with tempfile.TemporaryDirectory(prefix='local-figures-test-') as temp:
            root = Path(temp)
            (root / 'figures/nested').mkdir(parents=True)
            (root / 'figures/example.pdf').write_bytes(b'local-only figure')
            (root / 'figures/nested/example.png').write_bytes(b'local-only image')
            (root / 'README.md').write_text('retained documentation\n')
            self.assertEqual([str(p.relative_to(root)) for p in release_files(root)],
                             ['README.md'])

    def test_local_screening_list_is_not_in_release_manifest(self):
        with tempfile.TemporaryDirectory(prefix='local-screening-test-') as temp:
            root = Path(temp)
            (root / 'configs').mkdir()
            (root / 'configs/broken_tasks.txt').write_text('local-only screening record\n')
            (root / 'configs/prompt_template.txt').write_text('retained template\n')
            self.assertEqual([str(p.relative_to(root)) for p in release_files(root)],
                             ['configs/prompt_template.txt'])

    def corrupted_copy(self, relative, mutate):
        temp = tempfile.TemporaryDirectory(prefix='study-gate-test-')
        self.addCleanup(temp.cleanup)
        root = Path(temp.name) / 'artifact'
        # Tests fail before the telemetry/hash stage; no large assets needed.
        shutil.copytree(ROOT / 'data', root / 'data')
        shutil.copytree(ROOT / 'tasks', root / 'tasks')
        path = root / relative
        with path.open(newline='') as stream:
            reader = csv.DictReader(stream)
            fields, records = reader.fieldnames, list(reader)
        mutate(records)
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        return root

    def rejected(self, root, message):
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, message):
                verify(root)

    def test_duplicate_run(self):
        root = self.corrupted_copy('data/runs_100.csv', lambda r: r.append(dict(r[0])))
        self.rejected(root, 'duplicate key')

    def test_extra_harness_run(self):
        def mutate(r):
            row = dict(r[0]); row['agent'] = 'goose'; r.append(row)
        self.rejected(self.corrupted_copy('data/runs_100.csv', mutate), 'scope must equal exactly')

    def test_nonpaper_archives_cannot_be_reintroduced(self):
        for relative in ('supplemental/goose_runs_100.csv',):
            with self.subTest(path=relative), tempfile.TemporaryDirectory(prefix='paper-scope-test-') as temp:
                root = Path(temp)
                path = root / relative
                path.parent.mkdir(parents=True)
                path.touch()
                with self.assertRaisesRegex(ValueError, 'out-of-study records'):
                    verify_package_scope(root)

    def test_extra_label(self):
        def mutate(r):
            row = dict(r[0]); row['instance'] = 'not-a-study-task'; r.append(row)
        self.rejected(self.corrupted_copy('data/failure_labels_100.csv', mutate), 'labels must equal')

    def test_stale_summary(self):
        def mutate(r):
            r[0]['llm_calls'] = str(int(r[0]['llm_calls']) - 1)
        self.rejected(self.corrupted_copy('data/cell_summary.csv', mutate), 'summary mismatch')

    def test_mismatched_audit_final(self):
        def mutate(r):
            r[0]['final_cls'] = str(int(r[0]['final_cls']) % 5 + 1)
        self.rejected(self.corrupted_copy('data/dual_audit/audit_records.csv', mutate), 'audit final mismatch')


if __name__ == '__main__':
    unittest.main()
