"""Exact-prefix routing, restricted optimizer oracle, and state-reuse CPU tests.

The context-sensitive toy backend is not evidence of Evo 2 GPU equivalence.
"""
import copy
import itertools
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prefix_planner import adaptive_plan, compact_tree, execute_plan, fixed_plan, settings, validate_plan
from test_cache import toy_scorer, prepare, params, forward, NullMeter
from cache_scorer import token_logprobs


OPTIONS = {'minimum_prefix': 1, 'alignment': 1, 'kv_bytes_per_token': 1,
           'fixed_state_bytes': 0, 'max_checkpoint_bytes': 1000,
           'snapshot_penalty_tokens': 0, 'restore_penalty_tokens': 0, 'underfill_weight': 0.0}


def full_score(sequences):
    ids, _ = prepare(list(sequences.values()))
    logits = forward(ids, params(len(sequences), ids.shape[1]))
    values = token_logprobs(logits[:, :-1], ids[:, 1:], torch).mean(axis=1)
    return dict(zip(sequences, map(float, values))), {}


class PrefixTests(unittest.TestCase):

    def test_tree_partition_matches_bruteforce_oracle(self):
        # Enumerate every legal subtree partition, independently of the DP.
        seqs = dict(zip('abcdef', ['AAAACCCC', 'AAAACCCT', 'AAAAGGGT',
                                  'CCCCAAAA', 'CCCCAAAT', 'TGGGGGGG']))
        names, nodes = compact_tree(seqs)
        def enumerate_costs(index):
            node = nodes[index]; n = node.stop - node.start
            values = [float(n * 8)]
            prefix = min(node.depth, 7)
            if n > 1 and prefix:
                values.append(8 + (n - 1) * (8 - prefix))
            if node.children:
                values += [sum(choice) for choice in itertools.product(*(enumerate_costs(c) for c in node.children))]
            return values
        plan = adaptive_plan(seqs, 4, OPTIONS)
        self.assertEqual(plan['estimated_work'], min(enumerate_costs(0)))
        self.assertLess(plan['estimated_work'], len(seqs) * 8)
        validate_plan(seqs, plan)

    def test_input_order_and_labels_do_not_control_adaptive_groups(self):
        seqs = {'a': 'AAAACCCC', 'b': 'AAAACCCT', 'c': 'CCCCAAAA'}
        a = adaptive_plan(seqs, 2, OPTIONS)
        b = adaptive_plan(dict(reversed(list(seqs.items()))), 2, OPTIONS)
        self.assertEqual(a['groups'], b['groups'])
        self.assertEqual(a['estimated_work'], b['estimated_work'])

    def test_shared_mutated_prefixes_are_discovered_without_reference_metadata(self):
        seqs = {'reference': 'ACGTACGTACGT', 'm1': 'TCGTACGTCCGT',
                'm2': 'TCGTACGTAGGT', 'other': 'GGGGGGGGGGGG'}
        plan = adaptive_plan(seqs, 2, OPTIONS)
        group = next(g for g in plan['groups'] if 'm1' in g['members'])
        self.assertEqual(set(group['members']), {'m1', 'm2'})
        self.assertEqual(group['prefix_length'], 8)
        self.assertTrue(any(g['prefix_length'] == 0 for g in plan['groups']))
        with patch('cache_scorer.PhaseMeter', NullMeter):
            cached, diagnostic = execute_plan(toy_scorer(3), seqs, plan, full_score,
                batch_size=2, reuse=True, initial_prefill_tokens=2)
            uncached, _ = execute_plan(toy_scorer(3), seqs, plan, full_score,
                batch_size=2, reuse=False, initial_prefill_tokens=2)
        self.assertEqual(cached, uncached)
        self.assertEqual(cached, full_score(seqs)[0])
        self.assertGreater(diagnostic['cache_hits'], 0)
        self.assertEqual(diagnostic['ordinary_sequence_count'], 2)
        self.assertEqual(diagnostic['ordinary_model_input_tokens'], 24)
        self.assertEqual(diagnostic['total_model_input_tokens'], 40)

    def test_equal_suffixes_with_different_history_do_not_enable_reuse(self):
        plan = adaptive_plan({'a': 'ACCCCCCC', 'b': 'TCCCCCCC'}, 2, OPTIONS)
        self.assertTrue(all(g['prefix_length'] == 0 for g in plan['groups']))

    def test_snapshot_budget_limits_candidates_and_runtime_guard_precedes_capture(self):
        seqs = {'r': 'AAAACCCC', 'a': 'AAAACCCT', 'b': 'AAAACCCA'}
        limited = adaptive_plan(seqs, 2, {**OPTIONS, 'max_checkpoint_bytes': 3})
        for group in limited['groups']:
            self.assertLessEqual(group['estimated_checkpoint_bytes'], 3)
        plan = adaptive_plan(seqs, 2, OPTIONS)
        plan['options']['max_checkpoint_bytes'] = 1
        with patch('cache_scorer.capture_checkpoint', side_effect=AssertionError('budget checked too late')):
            cached, diagnostic = execute_plan(toy_scorer(3), seqs, plan, full_score,
                batch_size=2, reuse=True, initial_prefill_tokens=2)
        self.assertEqual(cached, full_score(seqs)[0])
        self.assertGreater(diagnostic['snapshot_budget_rejections'], 0)

    def test_duplicates_can_share_but_checkpoint_never_reaches_sequence_end(self):
        seqs = {'a': 'AAAACCCC', 'b': 'AAAACCCC'}
        plan = adaptive_plan(seqs, 2, OPTIONS)
        self.assertEqual(plan['groups'][0]['prefix_length'], 7)
        scores, _ = execute_plan(toy_scorer(3), seqs, plan, full_score, batch_size=2,
                                 initial_prefill_tokens=2)
        self.assertEqual(scores, full_score(seqs)[0])

    def test_fixed_grid_matches_existing_shared_reference_execution(self):
        seqs = {'r': 'AAAACCCCGGGGTTTT'}
        pairs = []
        for i in (4, 5, 9, 12):
            name = f'm{i}'
            seqs[name] = seqs['r'][:i] + 'N' + seqs['r'][i + 1:]
            pairs.append({'reference_id': 'r', 'variant_id': name, 'variant_offset_0based': i})
        plan = fixed_plan(seqs, pairs, spacing=4, batch_size=2)
        expected, _ = toy_scorer(3).score_shared_reference(seqs, pairs, checkpoint_spacing=4,
                                                          batch_size=2, initial_prefill_tokens=2)
        result, _ = execute_plan(toy_scorer(3), seqs, plan, full_score, batch_size=2,
                                  initial_prefill_tokens=2)
        self.assertEqual(result, expected)

    def test_invalid_partition_and_planner_parameters_are_rejected(self):
        seqs = {'a': 'AAAACCCC', 'b': 'AAAACCCT'}
        plan = adaptive_plan(seqs, 2, OPTIONS)
        broken = copy.deepcopy(plan)
        broken['groups'][0]['prefix_length'] = 8
        with self.assertRaisesRegex(ValueError, 'prefix length'):
            validate_plan(seqs, broken)
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            settings({'unknown': 1})
        with self.assertRaisesRegex(ValueError, 'Integer'):
            settings({'alignment': 1.5})

    def test_corrupt_partition_and_invalid_cost_settings_are_rejected(self):
        seqs = {'a': 'AAAACCCC', 'b': 'AAAACCCT'}
        plan = adaptive_plan(seqs, 2, OPTIONS)
        plan['groups'][0]['prefix_length'] = 8
        with self.assertRaises(ValueError): validate_plan(seqs, plan)
        for options in [{'alignment': 0}, {'underfill_weight': float('nan')}, {'typo': 1}]:
            with self.assertRaises(ValueError): settings(options)


if __name__ == '__main__':
    unittest.main()
