import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from frontier_estimate import aggregate, estimate, message_characters, validate_packaged
from study_data import ROOT


class FrontierEstimateTests(unittest.TestCase):
    def test_text_string_blocks_and_unicode(self):
        self.assertEqual(message_characters({'role': 'user', 'content': 'é文'}), 2)
        self.assertEqual(message_characters({'role': 'assistant', 'content': [
            {'type': 'text', 'text': 'ab'}, {'type': 'text', 'text': 'c'}]}), 3)

    def test_tools_count_even_without_visible_text(self):
        msg = {'role': 'assistant', 'content': None, 'tool_calls': [
            {'type': 'function', 'id': 'not-counted',
             'function': {'name': 'bash', 'arguments': '{}'}}]}
        self.assertEqual(message_characters(msg), 6)

    def test_metadata_excluded(self):
        self.assertEqual(message_characters({'role': 'assistant', 'content': 'abc',
            'timestamp': '2026-09-29', 'id': 'ignore', 'cache_control': {'type': 'ephemeral'}}), 3)

    def test_prefix_excludes_current_assistant_includes_previous_tools(self):
        messages = [
            {'role': 'user', 'content': 'abcd'},
            {'role': 'assistant', 'content': 'xy', 'tool_calls': [
                {'type': 'function', 'function': {'name': 'bash', 'arguments': '{}'}}]},
            {'role': 'tool', 'content': 'done'},
            {'role': 'assistant', 'content': 'z'}]
        result = estimate(messages)
        self.assertEqual(result['prompt_characters'], 20)
        self.assertEqual(result['completion_characters'], 9)
        self.assertEqual(result['estimated_total_tokens'], 7.25)

    def test_unknown_content_is_not_silently_discarded(self):
        with self.assertRaises(ValueError):
            message_characters({'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': 'x'}]})
        with self.assertRaises(ValueError):
            message_characters({'role': 'assistant', 'tool_calls': [
                {'type': 'function', 'function': {'name': 'bash', 'arguments': {}}}]})
        with self.assertRaises(ValueError):
            estimate([{'role': 'user', 'content': 'no response'}])

    def test_aggregate_includes_unsuccessful_runs(self):
        result = aggregate([
            dict(instance='a', resolved=True, prompt_characters=4, completion_characters=4),
            dict(instance='b', resolved=False, prompt_characters=8, completion_characters=4)])
        self.assertEqual(result['estimated_total_tokens'], 5)
        self.assertEqual(result['estimated_M_tokens_per_solve'], 5e-6)

    def test_shipped_estimates_and_headline(self):
        result = validate_packaged()
        self.assertEqual([round(r['estimated_M_tokens_per_solve'], 2)
                          for r in result['submissions']], [2.76, 1.03])
        self.assertEqual([r['resolved'] for r in result['submissions']], [68, 70])

    def test_rejects_stale_aggregate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copytree(ROOT / 'data/frontier', root / 'data/frontier')
            shutil.copytree(ROOT / 'tasks', root / 'tasks')
            path = root / 'data/frontier/tool_inclusive_estimates.json'
            result = json.loads(path.read_text())
            result['submissions'][0]['estimated_M_tokens_per_solve'] = 2.27
            path.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, 'frontier aggregate mismatch'):
                validate_packaged(root)
