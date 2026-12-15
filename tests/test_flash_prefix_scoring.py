"""CPU checks of batched request reconciliation and boundary likelihood assembly."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import flash_prefix_scoring as scoring


class FlashPrefixScoringTests(unittest.TestCase):
    def test_assembles_aligned_and_interior_mutations_in_one_batch(self):
        engine = SimpleNamespace(tokenizer=SimpleNamespace(tokenize=lambda s: list(s.encode())), block_size=2)
        sequences = {'reference': 'ACGTTG', 'aligned': 'ACATTG', 'interior': 'ACGCTG'}
        pairs = [{'reference_id': 'reference', 'variant_id': 'aligned', 'variant_offset_0based': 2},
                 {'reference_id': 'reference', 'variant_id': 'interior', 'variant_offset_0based': 3}]
        likelihoods = {'reference': [-1, -2, -3, -4, -5],
                       'aligned': [-1, -12, -13, -14, -15],
                       'interior': [-1, -2, -23, -24, -25]}
        calls = []

        @contextmanager
        def observe(engine, targets, boundaries):
            self.assertEqual(targets, {tuple(b'ACGTTG'): {(1, ord('A'))}})
            boundaries[tuple(b'ACGTTG'), 1, ord('A')] = -12.
            yield {}

        def prompts(engine, requests, read, trace):
            calls.append((list(requests), read))
            results = {}
            for name in requests:
                values = np.array(likelihoods[name], dtype=np.float32)
                hit = 2 if read else 0
                values[:hit] = np.nan
                results[name] = (values, hit, [(hit, 6, (4, 4) if read else (6,))])
            return results

        with (patch.object(scoring, 'observe_prompt_rows', observe), patch.object(scoring, 'prompts', prompts)):
            cached, detail = scoring.score_prefixes(engine, sequences, pairs, True, None, record_token_scores=True)
            control, _ = scoring.score_prefixes(engine, sequences, pairs, False, None)

        self.assertEqual(calls, [(['reference'], False), (['aligned', 'interior'], True),
                                 (['reference'], False), (['aligned', 'interior'], False)])
        self.assertEqual(detail['hits'], {'aligned': 2, 'interior': 2})
        self.assertEqual(detail['first_changed_logprobs'], {'aligned': -12., 'interior': -23.})
        self.assertEqual(detail['max_concurrent_requests'], 2)
        self.assertEqual(detail['token_logprobs'], likelihoods)
        self.assertEqual(cached, control)

    def test_reconciles_scrambled_worker_order_and_rejects_wrong_targets(self):
        inputs = {'a': [1, 2, 3, 4], 'b': [1, 2, 4, 5]}
        trace = {}

        def generate(prompts, params, use_tqdm):
            trace.update({'42-random': [(1, 4, (3, 3))], '41-random': [(1, 4, (3, 3))]})
            return [SimpleNamespace(request_id=name, prompt_token_ids=ids, num_cached_tokens=1,
                        prompt_logprobs=FakeLogprobs(ids))
                    for name, ids in zip(('41', '42'), prompts, strict=True)]

        engine = SimpleNamespace(_prompts=lambda ids: ids, llm=SimpleNamespace(generate=generate))
        with patch.dict(sys.modules, {'vllm': SimpleNamespace(SamplingParams=lambda **kwargs: kwargs)}):
            result = scoring.prompts(engine, inputs, True, trace)
        self.assertEqual([hit for _, hit, _ in result.values()], [1, 1])
        bad = SimpleNamespace(prompt_token_ids=inputs['b'], prompt_logprobs=FakeLogprobs(inputs['a']),
                              num_cached_tokens=1)
        with self.assertRaisesRegex(ValueError, 'evaluated targets'):
            scoring.decode_prompt_rows(bad, inputs['b'], True, [(1, 4, (3, 3))])

    def test_groups_whole_families_and_requests_the_checkpoint_in_both_modes(self):
        def split(request, proposed):
            return request.shared_prefix_boundary or proposed

        scheduler = SimpleNamespace(need_mamba_block_aligned_split=True, _mamba_block_aligned_split=split)
        core = SimpleNamespace(scheduler=scheduler)
        llm = SimpleNamespace(llm_engine=SimpleNamespace(engine_core=SimpleNamespace(engine_core=core)))
        engine = SimpleNamespace(llm=llm, tokenizer=SimpleNamespace(tokenize=lambda s: list(s.encode())), block_size=2)
        sequences = {'r0': 'ACGAAC', 'r1': 'GCGTAA', 'r2': 'TCGGTC',
                     'a0': 'ACGCAC', 'a1': 'GCGAAA', 'a2': 'TCGATC', 'a3': 'ACGGAC'}
        pairs = [{'reference_id': f'r{ref}', 'variant_id': f'a{alt}', 'variant_offset_0based': 3}
                 for alt, ref in enumerate((0, 1, 2, 0))]
        calls = []

        def prompts(engine, requests, read, trace):
            calls.append((list(requests), read))
            results = {}
            for name, ids in requests.items():
                req = SimpleNamespace(shared_prefix_boundary=0, prompt_token_ids=ids)
                boundary = scheduler._mamba_block_aligned_split(req, 6)
                hit = 2 if read else 0
                spans = [(0, 2, (2,)), (2, 6, (4,))] if boundary == 2 else [(hit, 6, (6-hit,))]
                self.assertEqual(boundary, 2 if name.startswith('r') else 6)
                values = np.arange(5, dtype=np.float32)
                values[:hit] = np.nan
                results[name] = (values, hit, spans)
            return results

        with (patch.object(scoring, 'observe_prompt_rows', return_value=nullcontext({})),
              patch.object(scoring, 'prompts', prompts)):
            for reuse in (True, False):
                calls.clear()
                scores, d = scoring.score_prefixes(engine, sequences, pairs, reuse, None, reference_families_per_group=2)
                self.assertEqual(calls, [(['r0', 'r1'], False), (['a0', 'a3', 'a1'], reuse),
                                         (['r2'], False), (['a2'], reuse)])
                self.assertEqual(scores, dict.fromkeys(sequences, 2.0))
                self.assertEqual(d['reference_checkpoints'], dict.fromkeys(('r0', 'r1', 'r2'), 2))
                self.assertEqual(d['engine_score_calls'], 4)
                self.assertEqual(d['observed_cached_tokens'], 8 if reuse else 0)
                self.assertIs(scheduler._mamba_block_aligned_split, split)

    def test_captures_the_alternate_from_the_correct_anchor_projection(self):
        requests = {'0-random': SimpleNamespace(num_computed_tokens=0, prompt_token_ids=[0, 1, 2, 3]),
                    '1-random': SimpleNamespace(num_computed_tokens=0, prompt_token_ids=[1, 2, 3, 0])}
        runner = SimpleNamespace(num_prompt_logprobs={name: 0 for name in requests}, requests=requests,
            model=SimpleNamespace(compute_logits=lambda states: states), model_config=SimpleNamespace(logprobs_mode='raw_logprobs'),
            sampler=SimpleNamespace(compute_logprobs=lambda logits: logits.log_softmax(dim=-1, dtype=torch.float32)))

        def score(states, scheduled):
            for chunk in states:
                runner.model.compute_logits(chunk)

        runner._get_prompt_logprobs_dict = score
        engine = SimpleNamespace(_runner=lambda: runner)
        states = [torch.arange(8).reshape(2, 4).float(), torch.arange(8, 16).reshape(2, 4).float() ** 2]
        ids = tuple(requests['1-random'].prompt_token_ids)
        captured = {}
        with patch.dict(sys.modules, {'vllm.v1.outputs': SimpleNamespace(
                LogprobsTensors=SimpleNamespace(empty_cpu=lambda *args: None))}):
            with scoring.observe_prompt_rows(engine, {ids: {(1, 0)}}, captured) as trace:
                runner._get_prompt_logprobs_dict(states, dict.fromkeys(requests, 2))
        self.assertEqual(captured, {(ids, 1, 0): states[1][1].log_softmax(dim=0)[0].item()})
        self.assertEqual(trace['1-random'], [(0, 2, (2, 2))])


class FakeLogprobs:
    def __init__(self, ids):
        self.start_indices = [0, 0, 1, 2]
        self.token_ids = [-1, *ids[2:]]
        self.logprobs = [float('nan'), -1., -2.]

    def __len__(self):
        return len(self.start_indices)
