"""Regression tests for the release calculations (no model/GPU required)."""
import copy
import unittest
import json
from study_data import ROOT, agreement, integer, keyed, rounded, rows, summarize
from frontier_replay_check import estimate


class CalculationTests(unittest.TestCase):
    def test_duplicate_rejected(self):
        row = dict(model='qwen', agent='opencode', instance='task')
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            keyed([row, row])

    def test_missing_not_zero(self):
        self.assertEqual(integer('0'), 0)
        with self.assertRaises(ValueError):
            integer('')

    def test_round_half_up(self):
        self.assertEqual(rounded('118.5'), 119)
        self.assertEqual(rounded('214.526449'), 215)

    def test_paper_regression(self):
        runs = rows(ROOT / 'data/runs_100.csv')
        self.assertEqual(len(runs), 1800)
        self.assertEqual(len(keyed(runs)), 1800)
        sums = summarize(runs)
        # Entries ordered Qwen, GLM, Devstral; calls/tokens per solve (M).
        expected = {
            'opencode': [(110, '26.3'), (65, '6.9'), (23, '6.9')],
            'openhands': [(119, '15.6'), (57, '5.1'), (39, '4.3')],
            'mini-swe-agent': [(128, '9.5'), (92, '6.2'), (62, '9.9')],
            'sweagent': [(169, '87.8'), (147, '11.0'), (25, '6.7')],
            'acr': [(50, '4.8'), (86, '1.2'), (20, '1.1')],
            'agentless': [(4, '0.1'), (4, '0.2'), (4, '0.2')],
        }
        for agent, values in expected.items():
            for model, (calls, tokens) in zip(['qwen', 'glm', 'devstral'], values):
                s = sums[model, agent]
                self.assertEqual((s['median_calls'], str(s['tokens_per_solve_M'])), (calls, tokens))
        self.assertEqual(sums['qwen', 'sweagent']['llm_calls'], 29484)
        self.assertEqual(sums['glm', 'openhands']['llm_calls'], 6373)
        self.assertEqual(sums['glm', 'mini-swe-agent']['llm_calls'], 9883)
        self.assertEqual(sums['devstral', 'acr']['llm_calls'], 3234)
        self.assertEqual(sums['glm', 'openhands']['total_tok'], 214526449)

    def test_bad_scope_and_token_sum_rejected(self):
        row = rows(ROOT / 'data/runs_100.csv')[0]
        wrong = copy.deepcopy(row)
        wrong['agent'] = 'goose'
        with self.assertRaisesRegex(ValueError, 'out-of-study'):
            summarize([wrong])
        wrong = copy.deepcopy(row)
        wrong['total_tok'] = str(int(wrong['total_tok']) + 1)
        with self.assertRaisesRegex(ValueError, 'token sum'):
            summarize([wrong])

    def test_agreement(self):
        result = agreement(rows(ROOT / 'data/dual_audit/audit_records.csv'))
        self.assertEqual((result['agree'], result['pairs'], result['disagreements']), (784, 1100, 316))
        self.assertAlmostEqual(result['cohen_kappa'], 0.5998673898829532)
        self.assertAlmostEqual(result['expected_agreement'], 0.28205619834710743)
        self.assertEqual(result['rater_a_counts'], [90, 377, 129, 142, 362])
        self.assertEqual(result['rater_b_counts'], [33, 387, 157, 78, 445])

    def test_kappa_known_cases(self):
        cases = [
            ([(1, 1), (2, 2)], 1.0),
            ([(1, 1), (1, 2), (2, 1), (2, 2)], 0.0),
            ([(1, 2), (2, 1)], -1.0),
            ([(1, 1), (1, 2), (2, 2), (2, 2)], 0.5),
        ]
        for pairs, expected in cases:
            with self.subTest(pairs=pairs):
                records = [dict(model='qwen', agent='opencode', instance=str(i),
                                rating_a=str(a), rating_b=str(b))
                           for i, (a, b) in enumerate(pairs)]
                self.assertAlmostEqual(agreement(records)['cohen_kappa'], expected)

    def test_kappa_undefined_and_incomplete_ratings(self):
        with self.assertRaisesRegex(ValueError, 'no rating pairs'):
            agreement([])
        row = dict(model='qwen', agent='opencode', instance='task',
                   rating_a='1', rating_b='1')
        with self.assertRaisesRegex(ValueError, 'undefined'):
            agreement([row])
        row['rating_b'] = '0'
        with self.assertRaisesRegex(ValueError, 'completed classes'):
            agreement([row])

    def test_diagnostic_prefix_excludes_current_response(self):
        messages = [{'role': 'user', 'content': 'question'},
                    {'role': 'assistant', 'content': 'answer'},
                    {'role': 'tool', 'content': 'result'},
                    {'role': 'assistant', 'content': 'final'}]
        sizes = [len(json.dumps(m, ensure_ascii=False)) for m in messages]
        value = estimate(messages)
        self.assertEqual(value['assistant_turns'], 2)
        self.assertEqual(value['prompt_characters'], sizes[0] + sum(sizes[:3]))
        self.assertEqual(value['completion_characters'], sizes[1] + sizes[3])

    def test_diagnostic_missing_role_rejected(self):
        with self.assertRaises(ValueError):
            estimate([{'content': 'not a valid message'}])


if __name__ == '__main__':
    unittest.main()
