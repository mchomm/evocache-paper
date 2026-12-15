"""Scoring and planning for the Vortex and BioNeMo measurements."""
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
import time

from benchmark_utils import file_hash
from cache_scorer import CachedScorer
from prefix_planner import adaptive_plan, execute_plan, fixed_plan, settings
from prefix_schedule import RuntimeCosts, scheduled_plan

ROOT = Path(__file__).resolve().parents[1]
HOST_METHODS = ('vortex', 'vortex_fp32', 'fixed', 'adaptive', 'scheduled',
                'fixed_recompute', 'adaptive_recompute', 'scheduled_recompute')


def capped_fixed(sequences, pairs, spacing, batch, options):
    """Apply the same explicit snapshot ceiling to fixed and adaptive candidates."""
    return cap_fixed_plan(sequences, fixed_plan(sequences, pairs, spacing, batch), options)


def cap_fixed_plan(sequences, plan, options):
    spacing = plan['spacing']
    maximum = max(0, (options['max_checkpoint_bytes']-options['fixed_state_bytes'])//options['kv_bytes_per_token'])
    maximum = maximum//spacing*spacing
    grouped, active = defaultdict(set), set()
    for group in plan['groups']:
        prefix = min(group['prefix_length'], maximum)
        if prefix:
            grouped[(group['anchor_id'], prefix)].update(group['members'])
            active.update(group['members'])
    groups = [{'anchor_id': a, 'prefix_length': p, 'members': [a]+sorted(names-{a})}
              for (a, p), names in sorted(grouped.items())]
    ordinary = sorted(set(sequences)-active)
    if ordinary:
        groups.append({'anchor_id': ordinary[0], 'prefix_length': 0, 'members': ordinary})
    return {**plan, 'groups': groups, 'options': options}


def make_execution_plan(sequences, pairs, strategy, execution, profile, runtime_costs=None):
    started = time.perf_counter()
    policy = strategy['method'].removesuffix('_recompute')
    batch, cap = strategy['batch_size'], strategy['checkpoint_cap_tokens']
    options = settings(execution.get('prefix_planner',
        {'max_checkpoint_bytes': execution['max_checkpoint_bytes']}))
    if cap is not None:
        options['max_checkpoint_bytes'] = min(options['max_checkpoint_bytes'],
                                             options['fixed_state_bytes']+cap*options['kv_bytes_per_token'])
    if policy == 'fixed':
        plan = (fixed_plan(sequences, pairs, execution['checkpoint_spacing'], batch)
            if execution.get('uncapped_grid') else
            capped_fixed(sequences, pairs, execution['checkpoint_spacing'], batch, options))
    elif policy == 'adaptive':
        plan = adaptive_plan(sequences, batch, options)
    elif policy == 'scheduled':
        projected = {**profile, 'batch_size': batch}
        costs = runtime_costs if runtime_costs is not None else RuntimeCosts(projected,
            {'total_allocated_budget_bytes': 32*2**30,
             'memory_margin_bytes': execution['memory_margin_bytes']})
        plan = scheduled_plan(sequences, pairs, costs, execution['checkpoint_spacing'], batch, options)
    else:
        raise ValueError('Unknown cached policy')
    # Include cap processing and planner DP. Fit calibrated runtime models once
    # during resident setup, matching the established benchmark's timing scope.
    plan['planning_seconds'] = time.perf_counter()-started
    return plan


class HostBackend:
    methods = HOST_METHODS

    def __init__(self, design, sequences, out, deadline, torch):
        from evo2 import Evo2
        from prefix_calibration import calibrate
        from benchmark_panel import official_check
        self.design, self.deadline, self.torch = design, deadline, torch
        checkpoint = ROOT/design['model']['checkpoint']
        if file_hash(checkpoint) != design['model']['sha256']:
            raise ValueError('Host weights differ from the pinned NVIDIA source checkpoint')
        started = time.perf_counter()
        self.evo = Evo2('evo2_7b', local_path=str(checkpoint))
        self.evo.model.eval()
        torch.cuda.synchronize()
        self.load_seconds = time.perf_counter()-started
        official_check(self.evo, out)
        self.scorer = CachedScorer(self.evo, compact_states=True)
        e = design['execution']
        self.scorer.chunk_size = e['chunk_size']
        if not any(m.startswith('scheduled') for m in e['methods']):
            self.profile, self.costs = None, {}
            return
        from benchmark_utils import write_json
        seqs = sequences
        self.profile = calibrate(self.scorer, seqs, e['batch_size'], e['initial_prefill_tokens'],
            e['calibration_repeats'], deadline,
            extra_prefixes=design.get('offsets', [design.get('first_offset', 4096)]))
        self.profile['checkpoint_sha256'] = design['model']['sha256']
        self.costs = {batch: RuntimeCosts({**self.profile, 'batch_size': batch},
            e.get('prefix_schedule', {'total_allocated_budget_bytes': 32*2**30,
                                    'memory_margin_bytes': e['memory_margin_bytes']}))
            for batch in range(1, e['batch_size']+1)}
        write_json(out/'prefix-calibration.json', self.profile)

    def execute(self, sequences, pairs, strategy):
        from benchmark_panel import gpu_measure, score_full_sequences

        e, scorer = self.design['execution'], self.scorer
        method, batch = strategy['method'], strategy['batch_size']
        precision = 'fp32' if method == 'vortex_fp32' else 'native'
        def run():
            if method.startswith('vortex'):
                return score_full_sequences(self.evo, scorer, sequences, batch, precision, self.deadline)
            plan = make_execution_plan(sequences, pairs, strategy, e, self.profile, self.costs.get(batch))
            from prefix_calibration import snapshot_admission
            admission = (snapshot_admission(scorer, self.costs[batch])
                if e.get('check_admission') and method.removesuffix('_recompute') == 'scheduled'
                else nullcontext())
            with (admission, scorer.use_iir_backend(strategy.get('iir_backend', 'aggregated_rowwise')),
                  scorer.use_likelihood_precision('native'),
                  scorer.use_storage_mode(strategy.get('storage_mode', 'production'))):
                return execute_plan(scorer, sequences, plan,
                    lambda subset: score_full_sequences(self.evo, scorer, subset, batch, 'native', self.deadline),
                    reuse=not method.endswith('_recompute'), batch_size=batch, deadline=self.deadline,
                    profile_phases=strategy.get('profile_phases', False),
                    initial_prefill_tokens=e['initial_prefill_tokens'], record_fingerprint=True)
        return gpu_measure(self.torch, run)

    def close(self):
        pass


class NvidiaBackend:
    methods = ('nvidia',)

    def __init__(self, design, sequences, out, deadline, torch):
        from nvidia_backend import NvidiaScorer
        self.deadline, self.torch = deadline, torch
        if file_hash(ROOT/design['model']['checkpoint']) != design['model']['sha256']:
            raise ValueError('NVIDIA source weights differ from the pinned checkpoint')
        started = time.perf_counter()
        self.scorer = NvidiaScorer(design['model'], design['length'], out/'distributed-init',
            seed=design['execution']['seed'], audit_path=out/'checkpoint-audit.json', scoring_path='official')
        torch.cuda.synchronize()
        self.load_seconds = time.perf_counter()-started
        self.profile = None

    def execute(self, sequences, pairs, strategy):
        from benchmark_panel import gpu_measure

        return gpu_measure(self.torch, lambda: self.scorer.score(sequences, strategy['batch_size'],
                                                               'fp32', self.deadline))

    def close(self):
        self.scorer.close()
