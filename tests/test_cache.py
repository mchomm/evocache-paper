"""CPU tests of branch independence and next-token likelihood accounting.

The tiny deterministic autoregressive backend is a mathematical test fixture,
not Evo2 validation or a performance benchmark. No CUDA model is loaded.
"""
import contextlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import cache_scorer
from cache_scorer import CachedScorer, capture_checkpoint, continuation_logprobs, restore_checkpoint, token_logprobs
from cache_workload import groups_for
from benchmark_utils import variant_scores


def params(batch, length):
    return {'mha': SimpleNamespace(seqlen_offset=0, max_batch_size=batch,
                lengths_per_sample=None, key_value_memory_dict={0: torch.zeros(batch, length, 1)}),
            **{k: SimpleNamespace(seqlen_offset=0, fir_state_dict={0: torch.zeros(batch, 1, 1)},
                 fir_inner_state_dict={}, state_dict={}) for k in cache_scorer.HYENA_KEYS}}


def forward(ids, state):
    """Context-sensitive predictions: all consumed symbols affect later logits."""
    batch = ids.shape[0]
    offset = state['mha'].seqlen_offset
    running = state['hcl'].fir_state_dict[0][:, 0, 0].clone()
    logits = []
    for i in range(ids.shape[1]):
        running = running * .71 + ids[:, i].float()
        center = torch.remainder(running, 5)
        logits.append(-(torch.arange(5)[None] - center[:, None]) ** 2 / 2)
        state['mha'].key_value_memory_dict[0][:batch, offset + i, 0] = running
    for key in cache_scorer.HYENA_KEYS:
        state[key].fir_state_dict[0] = running[:, None, None].clone()
    for value in state.values():
        value.seqlen_offset += ids.shape[1]
    if state['mha'].lengths_per_sample is not None:
        state['mha'].lengths_per_sample += ids.shape[1]
    return torch.stack(logits, axis=1)


def prepare(seqs, tokenizer=None):
    return torch.tensor([[dict(A=0, C=1, G=2, T=3, N=4)[x] for x in s] for s in seqs]), list(map(len, seqs))


class NullMeter:
    def __init__(self, torch):
        pass

    def phase(self, name):
        return contextlib.nullcontext()

    def finish(self):
        return {}


def fixture():
    seqs = {'r': 'ACGTACGTACGT', 'a': 'ACGAACGTACGT', 'b': 'ACGCACGTACGT', 'c': 'ACGGACGTACGT'}
    pairs = [{'reference_id': 'r', 'variant_id': n, 'variant_offset_0based': '3',
              'length': '12', 'ref': 'T', 'alt': seqs[n][3]} for n in ('a', 'b', 'c')]
    return seqs, pairs


def toy_scorer(chunk):
    scorer = object.__new__(CachedScorer)
    scorer.torch = torch
    scorer.chunk_size = chunk
    scorer.evo = SimpleNamespace(model=None, tokenizer=None)
    scorer.chunk_module = SimpleNamespace(_inner_iir_chunk=cache_scorer.parallel_iir_chunk)
    scorer.iir_backend = 'modal_fft'
    scorer.prepare_batch = prepare
    scorer.new_params = params
    scorer.prefill = lambda model, ids, state: forward(ids, state)
    scorer.block_forward = lambda model, ids, state: forward(ids, state)
    return scorer


class CacheTests(unittest.TestCase):

    def test_parallel_iir_adaptation_preserves_bf16_rounding_order(self):
        torch.manual_seed(12)
        batch, hidden, state_size, length = 2, 3, 4, 11
        cascade = SimpleNamespace(layer_idx=2,hidden_size=hidden,hyena_filter_groups=1,
            log_poles=-torch.rand(hidden,state_size,1),residues=torch.randn(hidden,state_size),
            D=torch.randn(hidden).bfloat16())
        x1,x2,v = (torch.randn(batch,hidden,length).bfloat16() for _ in range(3))
        initial=torch.randn(batch,hidden,state_size)
        state=initial.clone();outputs=[]
        for i in range(length):
            xv=x1[:,:,i]*v[:,:,i]
            state=cascade.log_poles[:,:,0].exp()[None]*state+xv.float()[:,:,None]
            convolution=(cascade.residues[None]*state).sum(-1).bfloat16()
            outputs.append((convolution+xv*cascade.D[None])*x2[:,:,i])
        ip=SimpleNamespace(state_dict={2:initial.clone()})
        got=cache_scorer.parallel_iir_chunk(cascade,x1,x2,v,ip,torch.bfloat16)
        self.assertEqual(got.dtype,torch.bfloat16)
        self.assertTrue(torch.equal(got,torch.stack(outputs,-1)))
        self.assertTrue(torch.allclose(ip.state_dict[2],state,atol=3e-6,rtol=3e-6))

    def test_cached_and_recomputed_scores_match_full_context_across_chunks_and_batches(self):
        seqs, pairs = fixture()
        ids, _ = prepare(list(seqs.values()))
        full = token_logprobs(forward(ids, params(4, 12))[:, :-1], ids[:, 1:], torch).mean(axis=1)
        expected = dict(zip(seqs, map(float, full)))
        with patch.object(cache_scorer, 'PhaseMeter', NullMeter):
            for chunk in (1, 2, 4, 9):
                for batch in (1, 2, 4):
                    for reuse in (False, True):
                        with self.subTest(chunk=chunk, batch=batch, reuse=reuse):
                            got, stats = toy_scorer(chunk).score(seqs, pairs, reuse, batch)
                            self.assertEqual(set(got), set(expected))
                            for name in expected:
                                self.assertAlmostEqual(got[name], expected[name], delta=1e-6)
                            for a, b in zip(variant_scores(pairs, got), variant_scores(pairs, expected)):
                                self.assertAlmostEqual(a['delta_score'], b['delta_score'], delta=1e-6)
                            self.assertEqual(stats['suffix_tokens_evaluated'], 4 * 9)
                            self.assertEqual(stats['prefix_tokens_evaluated'], 3 if reuse else 12)
                            self.assertEqual(stats['cache_hits'], 3 if reuse else 0)
                            # Repeat with empty cache and changed allele scheduling.
                            again, _ = toy_scorer(chunk).score(seqs, list(reversed(pairs)), reuse, batch)
                            self.assertEqual(got, again)

    def test_checkpoint_is_compact_and_branch_mutation_cannot_corrupt_saved_state(self):
        ids, _ = prepare(['ACGTACGT'])
        original = params(1, 8)
        logits = forward(ids[:, :3], original)
        lp = token_logprobs(logits[:, :-1], ids[:, 1:3], torch)
        saved = capture_checkpoint(original, 3, logits[:, -1], lp)
        self.assertEqual(saved.kv[0].shape, (1, 3, 1))
        saved_copy = saved.hyena['hcl']['fir_state_dict'][0].clone()
        original['hcl'].fir_state_dict[0].fill_(999)
        branch = params(3, 8)
        restore_checkpoint(saved, branch, 3, 8, torch)
        branch['hcl'].fir_state_dict[0][0].fill_(42)
        self.assertTrue(torch.equal(saved_copy, saved.hyena['hcl']['fir_state_dict'][0]))
        self.assertTrue(torch.equal(branch['hcl'].fir_state_dict[0][1], saved_copy[0]))
        branch['mha'].key_value_memory_dict[0][0, 0].fill_(999)
        self.assertNotEqual(saved.kv[0][0, 0].item(), 999)
        restored = params(1, 8)
        restore_checkpoint(saved, restored, 1, 8, torch)
        self.assertTrue(torch.equal(saved_copy, restored['hcl'].fir_state_dict[0]))

    def test_first_suffix_base_uses_final_prefix_prediction(self):
        prev = torch.tensor([[10., -10., -10.]])
        logits = torch.tensor([[[-10., 10., -10.], [-10., -10., 10.]]])
        ids = torch.tensor([[0, 1]])
        lp = continuation_logprobs(prev, logits, ids, torch)
        self.assertTrue(np.all(lp > -.001))
        self.assertTrue(np.all(token_logprobs(logits, ids, torch) < -10))

    def test_grouping_rejects_similar_but_nonidentical_prefix(self):
        seqs, pairs = fixture()
        seqs['a'] = 'TCGAACGTACGT'
        with self.assertRaisesRegex(ValueError, 'exactly identical'):
            groups_for(seqs, pairs)


if __name__ == '__main__':
    unittest.main()
