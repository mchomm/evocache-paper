"""Complete prompt likelihoods using the pinned Flash/vLLM prefix cache."""

from collections import defaultdict
from contextlib import contextmanager, nullcontext
from itertools import pairwise
from unittest.mock import patch

import numpy as np

from cache_scorer import check_deadline


@contextmanager
def observe_prompt_rows(engine, boundary_targets, boundary_values):
    """Mark skipped rows and retain selected alternate logprobs from anchor logits."""
    from vllm.v1.outputs import LogprobsTensors

    allocate = LogprobsTensors.empty_cpu
    runner = engine._runner()
    score = runner._get_prompt_logprobs_dict
    trace = defaultdict(list)

    def initialized(*args):
        rows = allocate(*args)
        rows.logprob_token_ids.fill_(-1)
        rows.logprobs.fill_(float('nan'))
        rows.selected_token_ranks.zero_()
        return rows

    def observed(hidden_states, num_scheduled_tokens):
        batch_shape = tuple(sorted(num_scheduled_tokens.values()))
        plans = []
        for request_id in runner.num_prompt_logprobs:
            scheduled = num_scheduled_tokens.get(request_id)
            if scheduled is None:
                continue
            request = runner.requests[request_id]
            start = request.num_computed_tokens
            trace[request_id].append((start, start + scheduled, batch_shape))
            if boundary_targets:
                ids = tuple(request.prompt_token_ids)
                count = min(scheduled, len(ids) - 1 - start)
                if count > 0:
                    selected = [(pos, token) for pos, token in boundary_targets.get(ids, ())
                                if start <= pos < start + count]
                    plans.append((ids, start, count, selected))

        if not any(plan[3] for plan in plans):
            return score(hidden_states, num_scheduled_tokens)

        # The pinned runner projects one slice per request in the order above.
        # Reuse those logits and reduce only the rows needed at aligned mutations.
        if runner.model_config.logprobs_mode not in ('raw_logprobs', 'processed_logprobs'):
            raise ValueError('Boundary capture requires vLLM log-probability scoring mode')
        pending = iter(plans)
        compute = runner.model.compute_logits

        def capture(states):
            ids, start, count, selected = next(pending)
            if states.shape[0] != count:
                raise ValueError('Flash prompt projection order differs from the aligned-boundary audit')
            logits = compute(states)
            if selected:
                rows = [pos - start for pos, _ in selected]
                tokens = [token for _, token in selected]
                logprobs = runner.sampler.compute_logprobs(logits[rows])
                for (pos, token), value in zip(selected, logprobs[range(len(rows)), tokens].tolist(), strict=True):
                    boundary_values[ids, pos, token] = value
            return logits

        with patch.object(runner.model, 'compute_logits', capture):
            result = score(hidden_states, num_scheduled_tokens)
        if next(pending, None) is not None:
            raise ValueError('Flash did not project every traced prompt chunk')
        return result

    with (patch.object(LogprobsTensors, 'empty_cpu', staticmethod(initialized)),
          patch.object(runner, '_get_prompt_logprobs_dict', observed)):
        yield trace


def decode_prompt_rows(output, ids, read, spans):
    positions = output.prompt_logprobs
    if output.prompt_token_ids != ids or len(positions) != len(ids) or not spans:
        raise ValueError('Flash did not return the expected prompt and all position indices')
    hit = output.num_cached_tokens
    if (hit != spans[0][0] or not 0 <= hit < len(ids)-1 or (not read and hit)
            or spans[-1][1] != len(ids)
            or any(left[1] != right[0] for left, right in pairwise(spans))):
        raise ValueError(f'Cache metadata disagrees with executed prompt rows: {hit}, {spans}')
    indices = np.asarray(positions.start_indices[1:], dtype=np.int64)
    token_ids = np.asarray(positions.token_ids)[indices]
    values = np.asarray(positions.logprobs, dtype=np.float32)[indices]
    if (not np.all(token_ids[:hit] == -1) or not np.all(np.isnan(values[:hit]))
            or not np.array_equal(token_ids[hit:], ids[hit+1:])
            or not np.isfinite(values[hit:]).all()):
        raise ValueError('Flash prefix holes and evaluated targets do not match the executed rows')
    return values, hit


def prompts(engine, inputs, read, trace):
    from vllm import SamplingParams

    trace.clear()
    params = SamplingParams(max_tokens=1, temperature=0., prompt_logprobs=0,
                            flat_logprobs=True, detokenize=False, skip_reading_prefix_cache=not read)
    outputs = engine.llm.generate(engine._prompts(list(inputs.values())), params, use_tqdm=False)
    # vLLM 0.26 appends a random suffix internally. Public RequestOutput uses
    # the original numeric ID from LLM.generate's request counter.
    by_external_id = {request_id.partition('-')[0]: spans for request_id, spans in trace.items()}
    if len(by_external_id) != len(trace) or len(by_external_id) != len(outputs):
        raise ValueError('Flash request IDs did not uniquely reconcile with the worker trace')
    result = {}
    for (name, ids), output in zip(inputs.items(), outputs, strict=True):
        spans = by_external_id[output.request_id]
        values, hit = decode_prompt_rows(output, ids, read, spans)
        result[name] = (values, hit, spans)
    return result


@contextmanager
def reference_checkpoints(engine, checkpoints):
    """Give the pinned scheduler a known shared-prefix junction for each reference."""
    scheduler = engine.llm.llm_engine.engine_core.engine_core.scheduler
    if not scheduler.need_mamba_block_aligned_split:
        raise ValueError('Reference checkpoints require the Flash align-mode scheduler')
    split = scheduler._mamba_block_aligned_split

    def split_at_checkpoint(request, *args, **kwargs):
        request.shared_prefix_boundary = checkpoints[tuple(request.prompt_token_ids)]
        return split(request, *args, **kwargs)

    with patch.object(scheduler, '_mamba_block_aligned_split', split_at_checkpoint):
        yield


def score_group(engine, sequences, pairs, reuse, deadline, record_token_scores, place_checkpoints):
    """Prime one group of references, then admit their variants together."""
    ids = {name: engine.tokenizer.tokenize(seq) for name, seq in sequences.items()}
    refs = {pair['reference_id'] for pair in pairs}
    if refs & {pair['variant_id'] for pair in pairs}:
        raise ValueError('Flash prefix scoring requires separate reference and variant IDs')
    targets = defaultdict(set)
    boundaries = {}
    checkpoints = {}
    # Collect the same reference logits in both wrapper modes.
    for pair in pairs:
        offset = int(pair['variant_offset_0based'])
        ref, alt = pair['reference_id'], pair['variant_id']
        if offset > 0 and offset % engine.block_size == 0:
            targets[tuple(ids[ref])].add((offset - 1, ids[alt][offset]))
        if place_checkpoints:
            tokens = tuple(ids[ref])
            depth = offset // engine.block_size * engine.block_size
            checkpoints[tokens] = min(checkpoints.get(tokens, depth), depth)

    check_deadline(deadline)
    with observe_prompt_rows(engine, targets, boundaries) as trace:
        anchors = {name: tokens for name, tokens in ids.items() if name in refs}
        with reference_checkpoints(engine, checkpoints) if place_checkpoints else nullcontext():
            anchor_results = prompts(engine, anchors, False, trace)
        for name, tokens in anchors.items():
            depth = checkpoints.get(tuple(tokens), 0)
            if depth and not any(end == depth for _, end, _ in anchor_results[name][2]):
                raise ValueError(f'Flash did not materialize the requested {depth}-token checkpoint for {name}')
        targets.clear()
        check_deadline(deadline)
        branch_results = prompts(engine, {p['variant_id']: ids[p['variant_id']] for p in pairs}, reuse, trace)

    results = {**anchor_results, **branch_results}
    if results.keys() != ids.keys():
        raise ValueError('Flash prefix scoring requires complete reference/variant families')
    hits, changed = {}, {}
    for pair in pairs:
        ref, alt = pair['reference_id'], pair['variant_id']
        offset = int(pair['variant_offset_0based'])
        values, hit, _ = results[alt]
        if not 0 < offset < len(ids[alt]) or hit > offset or ids[alt][:hit] != ids[ref][:hit]:
            raise ValueError('The observed Flash hit crosses the audited variant boundary')
        values[:hit] = anchor_results[ref][0][:hit]
        if hit == offset:
            values[offset-1] = boundaries[tuple(ids[ref]), offset-1, ids[alt][offset]]
        if not np.isfinite(values).all():
            raise ValueError('The assembled Flash output is missing a likelihood')
        changed[alt] = float(values[offset-1])
        hits[alt] = hit

    scores = {name: float(values.mean(dtype=np.float32)) for name, (values, _, _) in results.items()}
    diagnostic = {'observed_cached_tokens': sum(hits.values()), 'hits': hits,
                  'prompt_rows': {n: [(a, b) for a, b, _ in spans] for n, (_, _, spans) in results.items()},
                  'first_changed_logprobs': changed, 'extra_boundary_requests': 0,
                  'retained_boundary_logprobs': len(boundaries), 'engine_score_calls': 2,
                  'outer_admission_limit': None, 'likelihood_precision': 'fp32',
                  'max_concurrent_requests': max(len(shape) for _, _, spans in results.values() for _, _, shape in spans),
                  'hybrid_cache_block_tokens': engine.block_size}
    if place_checkpoints:
        diagnostic['reference_checkpoints'] = {name: checkpoints[tuple(tokens)] for name, tokens in anchors.items()}
    if record_token_scores:
        diagnostic.update(token_logprobs={n: values.tolist() for n, (values, _, _) in results.items()},
                          prompt_batch_shapes={n: [shape for _, _, shape in spans]
                                               for n, (_, _, spans) in results.items()})
    return scores, diagnostic


def score_prefixes(engine, sequences, pairs, reuse, deadline, *, record_token_scores=False,
                   reference_families_per_group=None):
    if reference_families_per_group is None:
        return score_group(engine, sequences, pairs, reuse, deadline, record_token_scores, False)
    if type(reference_families_per_group) is not int or reference_families_per_group < 1:
        raise ValueError('Reference families per group must be a positive integer')

    families = defaultdict(list)
    for pair in pairs:
        families[pair['reference_id']].append(pair)
    refs = list(families)
    if set(refs) & {pair['variant_id'] for pair in pairs}:
        raise ValueError('Flash prefix scoring requires separate reference and variant IDs')

    scores = {}
    maps = ['hits', 'prompt_rows', 'first_changed_logprobs', 'reference_checkpoints']
    if record_token_scores:
        maps.extend(('token_logprobs', 'prompt_batch_shapes'))
    combined = {key: {} for key in maps}
    counters = ('engine_score_calls', 'observed_cached_tokens', 'retained_boundary_logprobs')
    combined.update(dict.fromkeys(counters, 0), max_concurrent_requests=0, reference_group_count=0,
                    extra_boundary_requests=0, outer_admission_limit=None, likelihood_precision='fp32',
                    hybrid_cache_block_tokens=engine.block_size,
                    reference_families_per_group=reference_families_per_group)
    for start in range(0, len(refs), reference_families_per_group):
        group_refs = refs[start:start+reference_families_per_group]
        rows = [row for ref in group_refs for row in families[ref]]
        names = group_refs + [row['variant_id'] for row in rows]
        inputs = {name: sequences[name] for name in names}
        values, diagnostic = score_group(engine, inputs, rows, reuse, deadline, record_token_scores, True)
        scores.update(values)
        for key in maps:
            combined[key].update(diagnostic[key])
        for key in counters:
            combined[key] += diagnostic[key]
        combined['max_concurrent_requests'] = max(combined['max_concurrent_requests'],
                                                   diagnostic['max_concurrent_requests'])
        combined['reference_group_count'] += 1
    if scores.keys() != sequences.keys() or len(combined['hits']) != len(pairs):
        raise ValueError('Grouped Flash scoring did not score each reference and variant exactly once')
    return scores, combined
