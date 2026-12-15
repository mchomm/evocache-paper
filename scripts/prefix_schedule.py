"""Multiple checkpoints per anchor, chosen with calibrated costs and memory limits.

The DP is exact only for the declared sorted, contiguous branch groups, candidate
positions and additive family cost. Whole-plan selection is a restricted search,
not an optimum over arbitrary prefix-tree executions or measured GPU runtime.
"""
from collections import defaultdict
import copy
import hashlib
import itertools
import json
import math
import time

from prefix_planner import adaptive_plan, checkpoint_bytes, fixed_plan, settings

DEFAULTS = {'total_allocated_budget_bytes': 32 * 2**30, 'memory_margin_bytes': 2 * 2**30,
            'selection_margin_fraction': .03, 'calibration_repeats': 2}


def schedule_settings(options=None):
    values = {**DEFAULTS, **(options or {})}
    if set(values) - set(DEFAULTS):
        raise ValueError('Unknown schedule setting')
    for key, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f'Invalid schedule setting: {key}')
        if key != 'selection_margin_fraction' and not isinstance(value, int):
            raise ValueError(f'Integer schedule setting required: {key}')
    if (values['total_allocated_budget_bytes'] <= values['memory_margin_bytes']
            or not 0 <= values['selection_margin_fraction'] < 1 or values['calibration_repeats'] < 1):
        raise ValueError('Invalid memory budget, selection margin or calibration repeats')
    return values


def lcp(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def nonnegative_fit(features, seconds):
    """Small nonnegative least-squares fit by enumerating active coefficient sets."""
    import numpy as np
    x, y = np.asarray(features, float), np.asarray(seconds, float)
    best = (float('inf'), np.zeros(x.shape[1]))
    for count in range(1, x.shape[1] + 1):
        for columns in itertools.combinations(range(x.shape[1]), count):
            coef = np.linalg.lstsq(x[:, columns], y, rcond=None)[0]
            if np.any(coef < 0):
                continue
            candidate = np.zeros(x.shape[1]); candidate[list(columns)] = coef
            error = float(np.sum((x @ candidate - y)**2))
            if error < best[0]:
                best = error, candidate
    return list(map(float, best[1]))


class RuntimeCosts:
    """Shape-based seconds and conservative allocated-memory envelope.

    Memory includes weights, live anchor, snapshot, branch states and temporaries
    as measured during calibration. It is not a bound on driver/reserved memory.
    """
    def __init__(self, profile, options=None):
        self.options = schedule_settings(options)
        self.profile = profile
        self.length, self.batch_size = profile['length'], profile['batch_size']
        self.chunk_size, self.initial = profile['chunk_size'], profile['initial_prefill_tokens']
        if profile['schema_version'] != 1 or min(self.length, self.batch_size, self.chunk_size, self.initial) < 1:
            raise ValueError('Invalid calibration geometry')
        if profile.get('backend') != 'aggregated_rowwise' or profile.get('likelihood_precision') != 'native':
            raise ValueError('Calibration backend or likelihood precision is incompatible')
        for field in ('full', 'prefill', 'blocks', 'captures', 'restores', 'inputs'):
            if not profile.get(field):
                raise ValueError(f'Missing calibration samples: {field}')
            for row in profile[field]:
                if not math.isfinite(row['seconds']) or row['seconds'] <= 0:
                    raise ValueError('Calibration timings must be finite and positive')
                if not isinstance(row['peak_allocated_bytes'], int) or row['peak_allocated_bytes'] < 0:
                    raise ValueError('Invalid calibrated memory measurement')
        self.coefficients = {}
        for batch in range(1, self.batch_size + 1):
            samples = [r for r in profile['blocks'] if r['batch_size'] == batch]
            if len(samples) < 3 or not any(r['batch_size'] == batch for r in profile['full']):
                raise ValueError('Calibration does not cover all execution batch sizes')
            self.coefficients[batch] = nonnegative_fit(
                [[1., r['tokens'], r['tokens'] * (r['prefix_length'] + r['tokens']/2) / self.length] for r in samples],
                [r['seconds'] for r in samples])
        self.id = hashlib.sha256(json.dumps(profile, sort_keys=True, allow_nan=False).encode()).hexdigest()

    @staticmethod
    def interpolate(rows, x, field):
        rows = sorted(rows, key=lambda r: r[field])
        if x <= rows[0][field]:
            return rows[0]['seconds'] * max(x, 1) / max(rows[0][field], 1)
        for a, b in zip(rows, rows[1:]):
            if x <= b[field]:
                weight = (x-a[field]) / (b[field]-a[field])
                return a['seconds']*(1-weight) + b['seconds']*weight
        return rows[-1]['seconds'] * x / max(rows[-1][field], 1)

    def full(self, count):
        batches, remainder = divmod(count, self.batch_size)
        table = {r['batch_size']: r['seconds'] for r in self.profile['full']}
        return batches*table[self.batch_size] + (table[remainder] if remainder else 0.)

    def advance(self, start, stop, batch=1):
        value = 0.
        if start == 0 and stop:
            first = min(stop, self.initial)
            value += self.interpolate(self.profile['prefill'], first, 'tokens')
            start = first
        a, b, c = self.coefficients[batch]
        while start < stop:
            tokens = min(stop-start, self.chunk_size)
            value += a + b*tokens + c*tokens*(start + tokens/2)/self.length
            start += tokens
        return value

    def capture(self, prefix):
        return self.interpolate(self.profile['captures'], prefix, 'prefix_length')

    def branch(self, prefix, count):
        result = 0.
        for batch in self.batches(count):
            rows = [r for r in self.profile['restores'] if r['batch_size'] == batch]
            result += self.interpolate(rows, prefix, 'prefix_length')
            result += next(r['seconds'] for r in self.profile['inputs'] if r['batch_size'] == batch)
            result += self.advance(prefix, self.length, batch)
        return result

    def batches(self, count):
        full, tail = divmod(count, self.batch_size)
        return [self.batch_size]*full + ([tail] if tail else [])

    def full_peak(self, count):
        sizes = set(self.batches(count))
        return max((r['peak_allocated_bytes'] for r in self.profile['full'] if r['batch_size'] in sizes), default=0)

    def cache_peak(self, prefix, count, planner_options):
        sizes = set(self.batches(count))
        # Subtract only the measured snapshot, retaining the live reference and
        # all branch/workspace allocations. Add the conservative proposed size.
        working = max((r['peak_allocated_bytes'] - r['snapshot_bytes'] for r in self.profile['blocks']
                       if r['batch_size'] in sizes), default=0)
        return max(working + checkpoint_bytes(prefix, planner_options), self.profile['reference_peak_allocated_bytes'])

    def fits(self, peak):
        return peak + self.options['memory_margin_bytes'] <= self.options['total_allocated_budget_bytes']


def validate_schedule(sequences, plan):
    """Anchors may repeat at different boundaries; every branch occurs once."""
    anchors, branches, ordinary, boundaries = set(), set(), set(), set()
    for group in plan['groups']:
        names, anchor, prefix = group['members'], group['anchor_id'], group['prefix_length']
        if not names or len(set(names)) != len(names) or anchor not in names or set(names)-set(sequences):
            raise ValueError('Invalid scheduled members or anchor')
        if isinstance(prefix, bool) or not isinstance(prefix, int) or not 0 <= prefix < len(sequences[anchor]):
            raise ValueError('Invalid scheduled prefix')
        if not prefix:
            if ordinary.intersection(names):
                raise ValueError('Repeated ordinary input')
            ordinary.update(names); continue
        if len(names) < 2 or (anchor, prefix) in boundaries:
            raise ValueError('Empty or repeated checkpoint group')
        boundaries.add((anchor, prefix)); anchors.add(anchor)
        for name in names:
            if sequences[name][:prefix] != sequences[anchor][:prefix]:
                raise ValueError('Scheduled checkpoint crosses a DNA difference')
            if name != anchor:
                if name in branches:
                    raise ValueError('Scheduled branch occurs twice')
                branches.add(name)
    if (anchors & branches or ordinary & (anchors | branches)
            or anchors | branches | ordinary != set(sequences)):
        raise ValueError('Scheduled coverage or anchor independence is invalid')


def family_schedule(sequences, anchor, members, costs, planner_options, spacing):
    """DP over (served branches, previous checkpoint).

    Branches sort by anchor LCP then ID. An ordinary leading portion is allowed;
    the remainder forms contiguous groups at increasing checkpoints. The DP
    minimizes the additive family estimate, not arbitrary groupings or a global
    batching objective. Complete plans are re-estimated with pooled ordinary work.
    """
    length = len(sequences[anchor])
    ordered = sorted((n for n in members if n != anchor), key=lambda n: (lcp(sequences[anchor], sequences[n]), n))
    limits = [min(lcp(sequences[anchor], sequences[n]), length-1) for n in ordered]
    maximum = max(0, (planner_options['max_checkpoint_bytes']-planner_options['fixed_state_bytes']) // planner_options['kv_bytes_per_token'])
    alignment = planner_options['alignment']
    candidates = {min(p, maximum)//alignment*alignment for p in limits}
    candidates.update(range(spacing, min(length, maximum+1), spacing))
    positions = sorted(p for p in candidates if planner_options['minimum_prefix'] <= p < length)
    n = len(ordered)
    if not n:
        return [], [anchor]
    # Positive-state entries are (seconds, checkpoint_count, predecessor_i, predecessor_p).
    states = [dict() for _ in range(n+1)]
    for i in range(n+1):
        if costs.fits(costs.full_peak(i)):
            states[i][0] = (costs.full(i), 0, None, None)
    advance = {(a, b): costs.advance(a, b) for b in positions for a in [0]+positions if a < b}
    branch = {(p, count): costs.branch(p, count) for p in positions for count in range(1, n+1)}
    feasible = {(p, count): costs.fits(costs.cache_peak(p, count, planner_options))
                for p in positions for count in range(1, n+1)}
    for i in range(n):
        for prefix in positions:
            if prefix > limits[i]:
                break
            previous = [(entry[0]+advance[(p, prefix)], entry[1], p)
                        for p, entry in states[i].items() if p < prefix]
            if not previous:
                continue
            base, count, prev = min(previous)
            base += costs.capture(prefix)
            for j in range(i+1, n+1):
                if not feasible[(prefix, j-i)]:
                    continue
                entry = (base + branch[(prefix, j-i)], count+1, i, prev)
                old = states[j].get(prefix)
                if old is None or entry[:2] < old[:2]:
                    states[j][prefix] = entry
    endings = [(entry[0]+costs.advance(p, length), entry[1], p) for p, entry in states[n].items() if p]
    if not endings or (costs.fits(costs.full_peak(n+1)) and costs.full(n+1) <= min(endings)[0]):
        return [], [anchor]+ordered
    _, _, prefix = min(endings)
    groups, i = [], n
    while prefix:
        entry = states[i][prefix]
        left, previous = entry[2:]
        groups.append({'anchor_id': anchor, 'members': [anchor]+sorted(ordered[left:i]), 'prefix_length': prefix})
        i, prefix = left, previous
    return list(reversed(groups)), ordered[:i]


def estimate_plan(sequences, plan, costs, planner_options):
    validate_schedule(sequences, plan)
    anchors = defaultdict(list)
    active, peak, seconds = set(), 0, 0.
    for group in plan['groups']:
        if group['prefix_length']:
            anchors[group['anchor_id']].append(group)
            active.update(group['members'])
    for anchor, groups in anchors.items():
        previous = 0
        for group in sorted(groups, key=lambda g: g['prefix_length']):
            prefix, count = group['prefix_length'], len(group['members'])-1
            if checkpoint_bytes(prefix, planner_options) > planner_options['max_checkpoint_bytes']:
                return {'feasible': False, 'seconds': None, 'peak_allocated_bytes': None}
            seconds += costs.advance(previous, prefix) + costs.capture(prefix) + costs.branch(prefix, count)
            peak = max(peak, costs.cache_peak(prefix, count, planner_options))
            previous = prefix
        seconds += costs.advance(previous, len(sequences[anchor]))
    ordinary = len(set(sequences)-active)
    seconds += costs.full(ordinary); peak = max(peak, costs.full_peak(ordinary))
    return {'feasible': costs.fits(peak), 'seconds': seconds,
            'peak_allocated_bytes': peak+costs.options['memory_margin_bytes']}


def scheduled_plan(sequences, pairs, costs, spacing=1024, batch_size=4, planner_options=None):
    started = time.perf_counter()
    planner_options = settings(planner_options)
    if (not sequences or len({len(s) for s in sequences.values()}) != 1
            or len(next(iter(sequences.values()))) != costs.length or batch_size != costs.batch_size or spacing < 1):
        raise ValueError('Workload differs from calibrated sequence length or batch size')
    names = sorted(sequences)
    candidates = {'full': {'groups': [{'anchor_id': names[0], 'members': names, 'prefix_length': 0}]},
        'fixed': fixed_plan(sequences, pairs, spacing, batch_size),
        'adaptive_v1': adaptive_plan(sequences, batch_size, planner_options)}
    reference_families = defaultdict(set)
    for pair in pairs:
        reference_families[pair['reference_id']].update((pair['reference_id'], pair['variant_id']))
    tree_families = [(g['anchor_id'], g['members']) for g in candidates['adaptive_v1']['groups'] if g['prefix_length']]
    for label, families in [('reference_schedule', sorted(reference_families.items())), ('tree_schedule', tree_families)]:
        groups, active = [], set()
        for anchor, members in families:
            if active.intersection(members):
                raise ValueError('Overlapping computational families')
            selected, _ = family_schedule(sequences, anchor, members, costs, planner_options, spacing)
            groups.extend(selected); active.update(members)
        cached = {n for g in groups for n in g['members']}
        ordinary = sorted(set(sequences)-cached)
        if ordinary:
            groups.append({'anchor_id': ordinary[0], 'members': ordinary, 'prefix_length': 0})
        candidates[label] = {'groups': groups}
    estimates = {key: estimate_plan(sequences, plan, costs, planner_options) for key, plan in candidates.items()}
    feasible = [key for key, value in estimates.items() if value['feasible']]
    if not feasible:
        raise ValueError('No candidate schedule fits the estimated allocation budget')
    incumbents = [key for key in ('fixed', 'adaptive_v1', 'full') if key in feasible]
    baseline = min(incumbents, key=lambda key: estimates[key]['seconds']) if incumbents else None
    chosen = min(feasible, key=lambda key: estimates[key]['seconds'])
    if baseline and chosen not in incumbents:
        if estimates[chosen]['seconds'] >= estimates[baseline]['seconds']*(1-costs.options['selection_margin_fraction']):
            chosen = baseline
    plan = copy.deepcopy(candidates[chosen])
    plan.update(policy='adaptive_schedule_dp', selected_candidate=chosen, candidate_estimates=estimates,
        estimated_seconds=estimates[chosen]['seconds'], estimated_peak_allocated_bytes=estimates[chosen]['peak_allocated_bytes'],
        total_allocated_budget_bytes=costs.options['total_allocated_budget_bytes'],
        options=planner_options, batch_size=batch_size, sequence_count=len(sequences), length=costs.length,
        calibration_id=costs.id,
        objective='Calibrated additive family DP and finite whole-plan selection; not globally optimal GPU runtime')
    validate_schedule(sequences, plan)
    plan['planning_seconds'] = time.perf_counter()-started
    return plan
