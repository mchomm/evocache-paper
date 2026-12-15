"""Independent DP oracle, calibrated-shape contracts and CPU execution fixtures."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from prefix_calibration import MemoryAdmissionError, calibrate, snapshot_admission, validate_reuse
from prefix_planner import execute_plan
from prefix_schedule import RuntimeCosts, family_schedule, lcp, nonnegative_fit, scheduled_plan, schedule_settings, validate_schedule
from test_cache import toy_scorer
from test_prefix_planner import OPTIONS, full_score


def profile_fixture(length=12, batch_size=2):
    """Synthetic timing data for CPU tests only; never used as GPU calibration."""
    profile = {'schema_version': 1, 'test_fixture': True, 'length': length, 'batch_size': batch_size,
        'chunk_size': 3, 'initial_prefill_tokens': 2, 'reference_peak_allocated_bytes': 1000,
        'branch_reserve_bytes': 200, 'calibration_seconds': .125, 'backend': 'aggregated_rowwise',
        'likelihood_precision': 'native', 'prefill': [{'tokens': 1, 'seconds': .02, 'peak_allocated_bytes': 1000},
        {'tokens': 2, 'seconds': .03, 'peak_allocated_bytes': 1000}],
        'full': [], 'blocks': [], 'captures': [], 'restores': [], 'inputs': []}
    prefixes=sorted({2,length//2,min(length-1,2*length//3)})
    for batch in range(1, batch_size+1):
        profile['full'].append({'batch_size': batch, 'seconds': .3+.1*batch, 'peak_allocated_bytes': 1000+100*batch})
        profile['inputs'].append({'batch_size': batch, 'seconds': .001*batch, 'peak_allocated_bytes': 1000})
        for prefix in prefixes:
            profile['restores'].append({'prefix_length': prefix, 'batch_size': batch,
                'seconds': .001*prefix*batch, 'peak_allocated_bytes': 1100})
            for tokens in (1, 2, 3):
                profile['blocks'].append({'prefix_length': prefix, 'tokens': tokens, 'batch_size': batch,
                    'seconds': .01+.005*batch*tokens+.002*tokens*(prefix+tokens/2)/length,
                    'peak_allocated_bytes': 1500+batch*100, 'snapshot_bytes': 100})
    profile['captures'] = [{'prefix_length': p, 'seconds': .001*p, 'peak_allocated_bytes': 1100} for p in prefixes]
    return profile


SCHEDULE = {'total_allocated_budget_bytes': 1000000, 'memory_margin_bytes': 0,
            'selection_margin_fraction': 0., 'calibration_repeats': 1}


class PrefixScheduleTests(unittest.TestCase):
    def test_family_dp_matches_exhaustive_placements_and_contiguous_partitions(self):
        class Costs:
            length=10; batch_size=2
            def full(self, count): return 20*count
            def advance(self, start, stop): return stop-start
            def capture(self, prefix): return 1.
            def branch(self, prefix, count): return (10-prefix)*count
            def full_peak(self, count): return count
            def cache_peak(self, prefix, count, options): return prefix+count
            def fits(self, peak): return peak < 100
        costs=Costs(); seqs={'r':'A'*10}
        for i, offset in enumerate((1, 3, 6, 8)):
            seqs[str(i)]='A'*offset+'C'+'A'*(9-offset)
        branches=sorted((n for n in seqs if n!='r'),key=lambda n:(lcp(seqs['r'],seqs[n]),n))
        values=[costs.full(5)]
        def enumerate_rest(left, previous, value):
            if left==len(branches):
                values.append(value+costs.advance(previous,10)); return
            for stop in range(left+1,len(branches)+1):
                for prefix in range(previous+1,lcp(seqs['r'],seqs[branches[left]])+1):
                    enumerate_rest(stop,prefix,value+costs.advance(previous,prefix)
                        +costs.capture(prefix)+costs.branch(prefix,stop-left))
        for ordinary in range(4):
            enumerate_rest(ordinary,0,costs.full(ordinary))
        groups,ordinary=family_schedule(seqs,'r',list(seqs),costs,OPTIONS,2)
        value=costs.full(len(ordinary));previous=0
        for group in groups:
            p=group['prefix_length'];value+=costs.advance(previous,p)+costs.capture(p)+costs.branch(p,len(group['members'])-1);previous=p
        value+=costs.advance(previous,10)
        self.assertEqual(value,min(values))
        self.assertGreater(len(groups),1)
        self.assertEqual(len({g['anchor_id'] for g in groups}),1)

    def test_fit_preserves_nonnegative_costs_and_rejects_missing_or_corrupt_samples(self):
        coef=nonnegative_fit([[1,1],[1,2],[1,3]],[3,5,7])
        self.assertAlmostEqual(coef[0],1);self.assertAlmostEqual(coef[1],2)
        costs=RuntimeCosts(profile_fixture(),SCHEDULE)
        self.assertGreater(costs.advance(2,11),0)
        for row in costs.coefficients.values():self.assertTrue(all(c>=0 for c in row))
        for mutation in ('nan','missing'):
            p=profile_fixture()
            if mutation=='nan':p['blocks'][0]['seconds']=float('nan')
            else:p['blocks']=[r for r in p['blocks'] if r['batch_size']!=2]
            with self.assertRaises(ValueError):RuntimeCosts(p,SCHEDULE)
        with self.assertRaises(ValueError):schedule_settings({'total_allocated_budget_bytes':1})
        identity={'gpu':'CPU fixture','weights':'fixture','chunks':3}
        validate_reuse({'compatibility':identity},identity)
        for profile in ({'compatibility':{**identity,'weights':'changed'}},
                        {'compatibility':identity,'test_fixture':True}):
            with self.assertRaisesRegex(ValueError,'incompatible'):validate_reuse(profile,identity)

    def test_calibration_uses_independent_restores_bounds_blocks_and_restores_dispatch(self):
        import torch
        scorer=toy_scorer(3)
        class CpuTorch:
            cuda=SimpleNamespace(synchronize=lambda:None,reset_peak_memory_stats=lambda:None,
                empty_cache=lambda:None,memory_allocated=lambda:1000,max_memory_allocated=lambda:2000,
                get_device_properties=lambda _:SimpleNamespace(name='CPU TEST FIXTURE',uuid='CPU'))
            def __getattr__(self,key):return getattr(torch,key)
        scorer.torch=CpuTorch()
        scorer.evo.score_sequences=lambda inputs,**kwargs:list(full_score(dict(enumerate(inputs)))[0].values())
        kernel=scorer.chunk_module._inner_iir_chunk
        profile=calibrate(scorer,{'r':'ACGTACGTACGT'},2,2,repeats=1)
        self.assertEqual(scorer.iir_backend,'modal_fft')
        self.assertIs(scorer.chunk_module._inner_iir_chunk,kernel)
        self.assertTrue(all(r['tokens']<=3 for r in profile['blocks']))
        self.assertEqual({r['batch_size'] for r in profile['blocks']},{1,2})
        RuntimeCosts(profile,SCHEDULE)
        with patch.object(scorer,'continue_sequence',side_effect=RuntimeError('CPU injected failure')):
            with self.assertRaisesRegex(RuntimeError,'injected'):calibrate(scorer,{'r':'ACGTACGTACGT'},2,2,repeats=1)
        self.assertIs(scorer.chunk_module._inner_iir_chunk,kernel)

    def test_schedule_coverage_exact_prefixes_determinism_and_candidate_fallback(self):
        seqs={'r':'ACGTACGTACGT','a':'ACGAACGTACGT','b':'ACGTACCTACGT','c':'ACGTACGTACGA'}
        pairs=[{'reference_id':'r','variant_id':n} for n in ('a','b','c')]
        costs=RuntimeCosts(profile_fixture(),SCHEDULE)
        a=scheduled_plan(seqs,pairs,costs,2,2,OPTIONS)
        b=scheduled_plan(dict(reversed(list(seqs.items()))),list(reversed(pairs)),costs,2,2,OPTIONS)
        self.assertEqual(a['groups'],b['groups']);self.assertEqual(a['selected_candidate'],b['selected_candidate'])
        validate_schedule(seqs,a)
        self.assertTrue(a['candidate_estimates'][a['selected_candidate']]['feasible'])
        for label in ('fixed','adaptive_v1','full'):self.assertIn(label,a['candidate_estimates'])
        # DNA identical after a difference cannot authorize reuse across it.
        bad={'groups':[{'anchor_id':'r','members':['r','a','b','c'],'prefix_length':5}]}
        with self.assertRaisesRegex(ValueError,'DNA difference'):validate_schedule(seqs,bad)
        altered=copy.deepcopy(a);altered['groups']*=2
        with self.assertRaises(ValueError):validate_schedule(seqs,altered)

    def test_memory_excludes_infeasible_candidates_and_snapshot_check_precedes_clone(self):
        seqs={'r':'ACGTACGTACGT','a':'ACGTACGTACGA'};pairs=[{'reference_id':'r','variant_id':'a'}]
        # Full b2 fits, cached working memory does not.
        costs=RuntimeCosts(profile_fixture(),{**SCHEDULE,'total_allocated_budget_bytes':1300})
        plan=scheduled_plan(seqs,pairs,costs,2,2,OPTIONS)
        self.assertEqual(plan['selected_candidate'],'full')
        self.assertFalse(plan['candidate_estimates']['fixed']['feasible'])
        with self.assertRaisesRegex(ValueError,'No candidate'):
            scheduled_plan(seqs,pairs,RuntimeCosts(profile_fixture(),{**SCHEDULE,'total_allocated_budget_bytes':900}),2,2,OPTIONS)
        import cache_scorer
        original=cache_scorer.capture_checkpoint
        scorer=SimpleNamespace(torch=SimpleNamespace(cuda=SimpleNamespace(memory_allocated=lambda:2000)))
        with patch('prefix_calibration.checkpoint_tensor_bytes',return_value=100), \
             patch('cache_scorer.capture_checkpoint',side_effect=AssertionError('must not clone')):
            with snapshot_admission(scorer,costs):
                with self.assertRaises(MemoryAdmissionError):cache_scorer.capture_checkpoint(None,2,None,None)
        self.assertIs(cache_scorer.capture_checkpoint,original)

    def test_multi_checkpoint_execution_matches_recompute_and_ordinary_scoring(self):
        seqs={'r':'ACGTACGTACGT','a':'ACGAACGTACGT','b':'ACGTACCTACGT','c':'ACGTACGTACGA'}
        groups=[{'anchor_id':'r','members':['r',n],'prefix_length':p} for n,p in [('a',2),('b',6),('c',10)]]
        plan={'policy':'adaptive_schedule_dp','groups':groups,'planning_seconds':0.,'options':OPTIONS}
        expected=full_score(seqs)[0];results=[]
        for reuse in (False,True):
            values,diagnostic=execute_plan(toy_scorer(3),seqs,plan,full_score,reuse=reuse,batch_size=2,initial_prefill_tokens=2)
            results.append(values);self.assertEqual(diagnostic['reference_scan_count'],1)
            for n in seqs:self.assertAlmostEqual(values[n],expected[n],places=6)
        self.assertEqual(results[0],results[1])


if __name__=='__main__':unittest.main()
