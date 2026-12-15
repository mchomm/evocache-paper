"""Offline exact-prefix partitions for scoring, independent of biological labels.

The compact-tree/grouping idea follows BatchLLM; checkpoint admission uses a
Marconi-inspired memory limit. Our additive work proxy and subtree-partition DP
are an adaptation, not a reproduction of either paper's complete scheduler.
"""
from dataclasses import dataclass, field
import math
import time


DEFAULTS = {
    'minimum_prefix': 128,
    'alignment': 128,
    'max_checkpoint_bytes': 512 * 2**20,
    'kv_bytes_per_token': 81920,
    'fixed_state_bytes': 32 * 2**20,
    'snapshot_penalty_tokens': 1024,
    'restore_penalty_tokens': 128,
    'underfill_weight': 0.25,
}


def settings(options=None):
    values = {**DEFAULTS, **(options or {})}
    if set(values) - set(DEFAULTS):
        raise ValueError('Unknown prefix planner option')
    for key in DEFAULTS:
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'Invalid planner setting: {key}')
        if key != 'underfill_weight' and not isinstance(value, int):
            raise ValueError(f'Integer planner setting required: {key}')
        if value < 0:
            raise ValueError(f'Negative planner setting: {key}')
    if min(values[k] for k in ('minimum_prefix', 'alignment', 'max_checkpoint_bytes', 'kv_bytes_per_token')) < 1:
        raise ValueError('Prefix lengths, memory limit and KV size must be positive')
    if values['underfill_weight'] > 1:
        raise ValueError('underfill_weight must lie in [0, 1]')
    return values


@dataclass
class Node:
    start: int
    stop: int
    depth: int
    children: list = field(default_factory=list)


def compact_tree(sequences):
    """Build a compact prefix tree; ranges avoid copying all descendant ID lists."""
    if not sequences or len({len(s) for s in sequences.values()}) != 1:
        raise ValueError('Prefix planning requires nonempty equal-length sequences')
    names = sorted(sequences, key=lambda n: (sequences[n], n))
    length = len(sequences[names[0]])
    nodes = []
    pending = [(0, len(names), 0, None)]
    while pending:
        start, stop, depth, parent = pending.pop()
        first, last = sequences[names[start]], sequences[names[stop - 1]]
        while depth < length and first[depth] == last[depth]:
            depth += 1
        index = len(nodes)
        nodes.append(Node(start, stop, depth))
        if parent is not None:
            nodes[parent].children.append(index)
        if depth < length:
            ranges, left = [], start
            while left < stop:
                right = left + 1
                symbol = sequences[names[left]][depth]
                while right < stop and sequences[names[right]][depth] == symbol:
                    right += 1
                ranges.append((left, right, depth + 1, index))
                left = right
            pending.extend(reversed(ranges))
    return names, nodes


def checkpoint_bytes(prefix, options):
    """Conservative single-snapshot estimate, not a bound on total GPU usage."""
    return options['fixed_state_bytes'] + prefix * options['kv_bytes_per_token']


def group_cost(count, length, prefix, batch_size, options):
    """Untuned token-work proxy including underfilled batches and copy penalties."""
    if prefix == 0:
        return float(count * length)
    others = count - 1
    batches = math.ceil(others / batch_size)
    tokens = length + others * (length - prefix)
    empty_lanes = batches * batch_size - others
    underfill = options['underfill_weight'] * ((batch_size - 1) * length + empty_lanes * (length - prefix))
    return float(tokens + underfill + options['snapshot_penalty_tokens'] + batches * options['restore_penalty_tokens'])


def validate_plan(sequences, plan):
    """Validate a complete, nonoverlapping computational partition from DNA alone."""
    seen = set()
    for group in plan['groups']:
        members, prefix = group['members'], group['prefix_length']
        if not members or len(members) != len(set(members)) or seen.intersection(members):
            raise ValueError('Prefix plan repeats an input sequence')
        if set(members) - set(sequences) or group['anchor_id'] not in members:
            raise ValueError('Prefix plan has an unknown member or anchor')
        length = len(sequences[members[0]])
        if not isinstance(prefix, int) or not 0 <= prefix < length:
            raise ValueError('Invalid planned prefix length')
        anchor = sequences[group['anchor_id']][:prefix]
        if any(sequences[name][:prefix] != anchor for name in members):
            raise ValueError('Planned reuse crosses a sequence difference')
        seen.update(members)
    if seen != set(sequences):
        raise ValueError('Prefix plan does not cover every sequence')


def adaptive_plan(sequences, batch_size=4, options=None):
    """Best subtree partition for this candidate set and additive work proxy.

    At each compact-tree node: use ordinary scoring; cache the whole subtree;
    or independently process its children. This does not optimize actual GPU
    runtime or arbitrary overlapping/nested checkpoint schedules.
    """
    started = time.perf_counter()
    if batch_size < 1:
        raise ValueError('Positive batch size required')
    options = settings(options)
    names, nodes = compact_tree(sequences)
    length = len(next(iter(sequences.values())))
    max_prefix = max(0, (options['max_checkpoint_bytes'] - options['fixed_state_bytes']) // options['kv_bytes_per_token'])
    costs, actions, candidates = {}, {}, 0
    for index in reversed(range(len(nodes))):
        node = nodes[index]
        count = node.stop - node.start
        choices = [(float(count * length), 'full', 0)]
        prefix = min(node.depth, length - 1, max_prefix)
        prefix -= prefix % options['alignment']
        if count > 1 and prefix >= options['minimum_prefix']:
            candidates += 1
            choices.append((group_cost(count, length, prefix, batch_size, options), 'cache', prefix))
        if node.children:
            choices.append((sum(costs[c] for c in node.children), 'split', 0))
        # Equal-cost choices prefer ordinary scoring, then fewer checkpoint groups.
        costs[index], action, prefix = min(choices, key=lambda x: x[0])
        actions[index] = action, prefix
    groups, pending = [], [0]
    while pending:
        index = pending.pop()
        node = nodes[index]
        action, prefix = actions[index]
        if action == 'split':
            pending.extend(reversed(node.children))
            continue
        members = names[node.start:node.stop]
        groups.append({'anchor_id': members[0], 'members': members, 'prefix_length': prefix,
            'estimated_checkpoint_bytes': checkpoint_bytes(prefix, options) if prefix else 0,
            'estimated_work': costs[index]})
    plan = {'policy': 'adaptive_tree_dp', 'groups': groups, 'node_count': len(nodes),
        'candidate_count': candidates, 'estimated_work': costs[0], 'options': options,
        'objective': 'Additive token-work proxy; not seconds or a global runtime optimum',
        'batch_size': batch_size, 'sequence_count': len(sequences), 'length': length}
    validate_plan(sequences, plan)
    plan['planning_seconds'] = time.perf_counter() - started
    return plan


def fixed_plan(sequences, pairs, spacing=1024, batch_size=4):
    """Keep the original streaming, per-biological-reference grid as a control.

    Prefixes shorter than one grid block use ordinary scoring. Multiple changes
    are allowed: only the first difference determines reference-prefix reuse.
    """
    started = time.perf_counter()
    if spacing < 1 or batch_size < 1:
        raise ValueError('Positive spacing and batch size required')
    bins = {}
    active = set()
    for pair in pairs:
        ref, name = pair['reference_id'], pair['variant_id']
        a, b = sequences[ref], sequences[name]
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))
        prefix = min(first, len(a) - 1) // spacing * spacing
        if prefix == 0:
            continue
        bins.setdefault((ref, prefix), []).append(name)
        active.update([ref, name])
    # Fixed groups may share an anchor across bins, just as the existing scorer.
    groups = [{'anchor_id': ref, 'members': [ref] + sorted(names), 'prefix_length': prefix}
              for (ref, prefix), names in sorted(bins.items())]
    full = sorted(set(sequences) - active)
    if full:
        groups.append({'anchor_id': full[0], 'members': full, 'prefix_length': 0})
    return {'policy': 'fixed_reference_grid', 'groups': groups, 'batch_size': batch_size,
            'sequence_count': len(sequences), 'length': len(next(iter(sequences.values()))),
            'spacing': spacing, 'planning_seconds': time.perf_counter() - started}


def plan_summary(plan):
    groups = plan['groups']
    shared = [g for g in groups if g['prefix_length']]
    return {**{key: plan[key] for key in ('selected_candidate', 'candidate_estimates', 'estimated_seconds',
            'estimated_peak_allocated_bytes', 'total_allocated_budget_bytes', 'calibration_id') if key in plan},
            'policy': plan['policy'], 'checkpoint_count': len(shared),
            'checkpoint_lengths': [g['prefix_length'] for g in shared],
            'group_sizes': [len(g['members']) for g in shared],
            'ordinary_sequence_count': sum(len(g['members']) for g in groups if not g['prefix_length']),
            'planning_seconds': plan['planning_seconds'], 'estimated_work': plan.get('estimated_work'),
            'node_count': plan.get('node_count'), 'candidate_count': plan.get('candidate_count')}


def execute_plan(scorer, sequences, plan, full_score, reuse=True, batch_size=4,
                 deadline=None, profile_phases=False, initial_prefill_tokens=1024, record_fingerprint=False):
    """Run either policy through the existing reference-scan/checkpoint scorer."""
    if plan['policy'] == 'adaptive_schedule_dp':
        from prefix_schedule import validate_schedule
        validate_schedule(sequences, plan)
    shared = [g for g in plan['groups'] if g['prefix_length']]
    computational_pairs = []
    boundaries = {}
    active = set()
    for group in shared:
        anchor, prefix = group['anchor_id'], group['prefix_length']
        if any(sequences[name][:prefix] != sequences[anchor][:prefix] for name in group['members']):
            raise ValueError('Prefix plan no longer matches the input')
        boundaries.setdefault(anchor, set()).add(prefix)
        active.update(group['members'])
        computational_pairs.extend({'reference_id': anchor, 'variant_id': name,
            'variant_offset_0based': prefix} for name in group['members'] if name != anchor)
    if len({p['variant_id'] for p in computational_pairs}) != len(computational_pairs):
        raise ValueError('Execution plan repeats a branch')
    if set(boundaries).intersection(p['variant_id'] for p in computational_pairs):
        raise ValueError('Execution plan uses a branch as a separate anchor')
    scores, diagnostic = {}, {}
    if shared:
        scores, diagnostic = scorer.score_shared_reference(
            {n: s for n, s in sequences.items() if n in active}, computational_pairs,
            checkpoint_spacing=1, reference_checkpoints={k: sorted(v) for k, v in boundaries.items()},
            reuse=reuse, batch_size=batch_size, deadline=deadline, profile_phases=profile_phases,
            first_checkpoint=0, initial_prefill_tokens=initial_prefill_tokens,
            max_checkpoint_bytes=plan.get('options', {}).get('max_checkpoint_bytes'))
    ordinary = {n: s for n, s in sequences.items() if n not in active}
    if ordinary:
        values, _ = full_score(ordinary)
        scores.update(values)
    ordinary_tokens = sum(map(len, ordinary.values()))
    diagnostic['ordinary_model_input_tokens'] = ordinary_tokens
    diagnostic['total_model_input_tokens'] = diagnostic.get('total_model_input_tokens', 0) + ordinary_tokens
    if set(scores) != set(sequences):
        raise ValueError('Prefix execution did not score every input exactly once')
    diagnostic.update(prefix_plan=plan_summary(plan), planning_seconds=plan['planning_seconds'],
                      ordinary_sequence_count=len(ordinary), prefix_policy=plan['policy'])
    if record_fingerprint:
        import hashlib
        import json
        started = time.perf_counter()
        payload = {'groups': plan['groups'], 'sequence_order': list(sequences), 'batch_size': batch_size,
            'chunk_size': scorer.chunk_size, 'initial_prefill_tokens': initial_prefill_tokens,
            'backend': getattr(scorer, 'iir_backend', None), 'likelihood': getattr(scorer, 'likelihood_precision', 'native')}
        diagnostic['plan_fingerprint'] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        diagnostic['planning_seconds'] += time.perf_counter()-started
    return scores, diagnostic
