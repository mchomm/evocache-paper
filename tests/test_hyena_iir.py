"""CPU mathematics/allocation checks, not Evo2 GPU acceptance or benchmarks."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cache_scorer import CachedScorer, parallel_iir_chunk
from hyena_iir import aggregated_iir_chunk, aggregated_rowwise_iir_chunk, ending_state


def fixture(batch=2, hidden=6, modes=5, length=29, groups=1):
    generator=torch.Generator().manual_seed(921)
    channels=groups if 1<groups<hidden else hidden
    cascade=SimpleNamespace(layer_idx=2,hidden_size=hidden,hyena_filter_groups=groups,
        log_poles=-torch.rand(channels,modes,1,generator=generator)*.8,
        residues=torch.randn(channels,modes,generator=generator),
        D=torch.randn(hidden,generator=generator))
    gates=[torch.randn(batch,hidden,length,generator=generator) for _ in range(3)]
    state=torch.randn(batch,hidden,modes,generator=generator)
    return cascade,gates,state


def recurrence(cascade,gates,initial):
    """Independent FP64 per-token recurrence with the specified input rounding."""
    x1,x2,v=gates
    poles=cascade.log_poles.double().squeeze(-1).exp()
    residues=cascade.residues.double()
    if 1<cascade.hyena_filter_groups<cascade.hidden_size:
        factor=cascade.hidden_size//cascade.hyena_filter_groups
        poles=poles.repeat_interleave(factor,0);residues=residues.repeat_interleave(factor,0)
    state=initial.double().clone();outputs=[]
    u=(x1*v).double()
    for t in range(x1.shape[-1]):
        state=poles[None]*state+u[:,:,t,None]
        z=(residues[None]*state).sum(-1)
        outputs.append(z)
    z=torch.stack(outputs,-1).float().to(x1.dtype)
    return (z+(x1*v)*cascade.D[None,:,None])*x2,state.float()


class IIRTests(unittest.TestCase):
    def test_outputs_and_end_state_match_independent_recurrence(self):
        # These tolerances cover FP32 arithmetic in small synthetic kernels only.
        for length in (1,2,17,129):
            for groups in (1,2,6):
                cascade,gates,initial=fixture(length=length,groups=groups)
                expected,ending=recurrence(cascade,gates,initial)
                for kernel in (parallel_iir_chunk,aggregated_iir_chunk,aggregated_rowwise_iir_chunk):
                    with self.subTest(length=length,groups=groups,kernel=kernel.__name__):
                        state=SimpleNamespace(state_dict={2:initial.clone()})
                        got=kernel(cascade,*gates,state,torch.float32)
                        torch.testing.assert_close(got,expected,atol=2e-5,rtol=2e-5)
                        torch.testing.assert_close(state.state_dict[2],ending,atol=1e-5,rtol=1e-5)

    def test_state_carries_across_chunks_and_independent_branches(self):
        cascade,gates,initial=fixture(length=37)
        expected,ending=recurrence(cascade,gates,initial)
        state=SimpleNamespace(state_dict={2:initial.clone()})
        pieces=[]
        for start,end in ((0,7),(7,20),(20,37)):
            pieces.append(aggregated_iir_chunk(cascade,*[x[:,:,start:end] for x in gates],state,torch.float32))
        torch.testing.assert_close(torch.cat(pieces,-1),expected,atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(state.state_dict[2],ending,atol=1e-5,rtol=1e-5)
        # Running another branch must not mutate the snapshot that seeded it.
        snapshot=state.state_dict[2].clone();saved=snapshot.clone()
        branch=SimpleNamespace(state_dict={2:snapshot})
        aggregated_iir_chunk(cascade,*gates,branch,torch.float32)
        self.assertTrue(torch.equal(snapshot,saved))

    def test_per_sequence_ending_states_match_across_batch_shapes(self):
        cascade, gates, initial = fixture(batch=4, hidden=6, modes=5, length=129)
        inputs = (gates[0] * gates[2]).float()
        times = torch.arange(inputs.shape[-1], dtype=torch.float32)
        powers = (cascade.log_poles * times).exp()
        state = ending_state(inputs, powers, initial, cascade.log_poles, per_sequence=True)
        for index in range(4):
            single = ending_state(inputs[index:index + 1], powers, initial[index:index + 1],
                                  cascade.log_poles, per_sequence=True)
            self.assertTrue(torch.equal(state[index:index + 1], single))
        expected = torch.bmm(inputs.flip(-1).permute(1, 0, 2), powers.transpose(1, 2)).permute(1, 0, 2)
        expected = expected + initial * (cascade.log_poles.squeeze(-1) * inputs.shape[-1]).exp()[None]
        original = ending_state(inputs, powers, initial, cascade.log_poles)
        self.assertTrue(torch.equal(original, expected))

    def test_per_sequence_backend_preserves_current_chunk_outputs(self):
        cascade, gates, initial = fixture(batch=4, length=129)
        old_state = SimpleNamespace(state_dict={2: initial.clone()})
        new_state = SimpleNamespace(state_dict={2: initial.clone()})
        old = aggregated_iir_chunk(cascade, *gates, old_state, torch.float32)
        new = aggregated_rowwise_iir_chunk(cascade, *gates, new_state, torch.float32)
        self.assertTrue(torch.equal(old, new))
        _, expected = recurrence(cascade, gates, initial)
        torch.testing.assert_close(new_state.state_dict[2], expected, atol=1e-5, rtol=1e-5)

    def test_slow_decay_and_noncontiguous_inputs(self):
        cascade,gates,initial=fixture(length=258)
        cascade.log_poles.fill_(-1e-5)
        gates=[x[:,:,::2] for x in gates]
        expected,ending=recurrence(cascade,gates,initial)
        state=SimpleNamespace(state_dict={2:initial.clone()})
        got=aggregated_iir_chunk(cascade,*gates,state,torch.float32)
        torch.testing.assert_close(got,expected,atol=5e-5,rtol=2e-5)
        torch.testing.assert_close(state.state_dict[2],ending,atol=2e-5,rtol=1e-5)

    def test_bf16_gate_and_d_add_rounding_order(self):
        cascade=SimpleNamespace(layer_idx=2,hidden_size=1,hyena_filter_groups=1,
            log_poles=torch.tensor([[[-.6931471805599453]]]),residues=torch.tensor([[.75]]),
            D=torch.tensor([.125],dtype=torch.bfloat16))
        gates=[torch.ones(1,1,4,dtype=torch.bfloat16),
               torch.tensor([[[.5,1.,2.,.25]]],dtype=torch.bfloat16),
               torch.tensor([[[1.,2.,3.,4.]]],dtype=torch.bfloat16)]
        initial=torch.tensor([[[2.]]])
        expected,ending=recurrence(cascade,gates,initial)
        state=SimpleNamespace(state_dict={2:initial.clone()})
        got=aggregated_iir_chunk(cascade,*gates,state,torch.bfloat16)
        self.assertEqual(got.dtype,torch.bfloat16)
        self.assertTrue(torch.equal(got,expected))
        torch.testing.assert_close(state.state_dict[2],ending)

    def test_no_batch_by_mode_history_or_complex_modal_fft_is_allocated(self):
        class Shapes(TorchDispatchMode):
            def __init__(self):self.shapes=[]
            def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                result=func(*args,**(kwargs or {}))
                self.shapes.extend(tuple(x.shape) for x in tree_leaves(result) if isinstance(x,torch.Tensor))
                return result
        cascade,gates,initial=fixture(batch=2,hidden=3,modes=5,length=17)
        state=SimpleNamespace(state_dict={2:initial.clone()})
        with Shapes() as shapes:
            aggregated_iir_chunk(cascade,*gates,state,torch.float32)
        self.assertTrue(shapes.shapes)
        self.assertTrue(all(len(shape)<=3 for shape in shapes.shapes),shapes.shapes)
        self.assertIn((3,5,17),shapes.shapes)  # filter powers, independent of batch

    def test_rollback_rejected_before_state_mutation(self):
        cascade,gates,initial=fixture()
        state=SimpleNamespace(state_dict={2:initial.clone()})
        with self.assertRaisesRegex(ValueError,'per-token rollback'):
            aggregated_iir_chunk(cascade,*gates,state,torch.float32,stash=object())
        self.assertTrue(torch.equal(state.state_dict[2],initial))

    def test_backend_dispatch_is_scoped_and_restored_after_errors(self):
        scorer=object.__new__(CachedScorer)
        scorer.chunk_module=SimpleNamespace(_inner_iir_chunk=parallel_iir_chunk)
        scorer.iir_backend='modal_fft'
        with scorer.use_iir_backend('aggregated_fft'):
            self.assertIs(scorer.chunk_module._inner_iir_chunk,aggregated_iir_chunk)
            self.assertEqual(scorer.iir_backend,'aggregated_fft')
            with self.assertRaisesRegex(RuntimeError,'fixture failure'):
                with scorer.use_iir_backend('modal_fft'):
                    raise RuntimeError('fixture failure')
            self.assertIs(scorer.chunk_module._inner_iir_chunk,aggregated_iir_chunk)
        self.assertIs(scorer.chunk_module._inner_iir_chunk,parallel_iir_chunk)
        self.assertEqual(scorer.iir_backend,'modal_fft')
        with scorer.use_iir_backend('aggregated_rowwise'):
            self.assertIs(scorer.chunk_module._inner_iir_chunk, aggregated_rowwise_iir_chunk)
            self.assertEqual(scorer.iir_backend, 'aggregated_rowwise')
        self.assertIs(scorer.chunk_module._inner_iir_chunk, parallel_iir_chunk)
        with self.assertRaisesRegex(ValueError,'Unknown'):
            with scorer.use_iir_backend('typo'):pass


if __name__=='__main__':unittest.main()
