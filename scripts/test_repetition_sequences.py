import unittest

from repetition_sequences import PACKAGED, THRESHOLD, longest_run, signature, summarise
from study_data import ROOT, rows


class RepetitionSequenceTests(unittest.TestCase):
    def test_signature(self):
        call = {'function': {'name': 'bash', 'arguments': '{"command": "ls"}'}}
        self.assertEqual(signature({'tool_calls': [call]}), (('bash', '{"command": "ls"}'),))
        self.assertEqual(signature('{"content": "text", "tool_calls": null}'), ())
        self.assertIsNone(signature(None))

    def test_longest_run(self):
        a, b = (('bash', 'x'),), (('bash', 'y'),)
        self.assertEqual(longest_run([a, a, a, b, a]), 3)
        self.assertEqual(longest_run([a, None, a, a]), 3)      # a missing response is skipped
        self.assertEqual(longest_run([a, (), a, a]), 2)        # a reply without a call ends a sequence
        self.assertEqual(longest_run([(), (), ()]), 1)
        self.assertEqual(longest_run([]), 0)

    def test_packaged_counts(self):
        self.assertEqual(THRESHOLD, 20)
        summary = summarise(rows(ROOT / PACKAGED), ROOT)
        self.assertEqual({k: v['runs'] for k, v in summary.items()}, {k: 100 for k in summary})
        self.assertEqual({k: v['with'] for k, v in summary.items()}, {
            ('qwen', 'sweagent'): 52, ('qwen', 'openhands'): 0, ('qwen', 'mini-swe-agent'): 9,
            ('qwen', 'opencode'): 13, ('glm', 'sweagent'): 0, ('devstral', 'sweagent'): 3})
        qwen_sweagent = summary[('qwen', 'sweagent')]
        self.assertEqual((qwen_sweagent['resolved_with'], qwen_sweagent['resolved_without']), (2, 20))


if __name__ == '__main__':
    unittest.main()
