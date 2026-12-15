"""Bounded, in-allocation timing samples for the new prefix schedule planner.

No model load or CUDA initialization occurs on import. Timings use synchronized
wall time, one warmup and configured measured repetitions. All setup, warmup and
sampling time is included in calibration_seconds and kept outside trial timers.
"""
from contextlib import contextmanager
import gc
import platform
import statistics
import time

from cache_scorer import (NoPhaseMeter, capture_checkpoint, check_deadline,
                          checkpoint_tensor_bytes, restore_checkpoint)


def validate_reuse(profile, compatibility):
    if profile.get('test_fixture') or profile.get('compatibility') != compatibility:
        raise ValueError('Calibration profile is synthetic or incompatible with the current model, GPU, runtime, threads or scoring sources')


def calibrate(scorer, sequences, batch_size, initial_prefill_tokens, repeats=2, deadline=None,
              extra_prefixes=()):
    torch = scorer.torch
    length = len(next(iter(sequences.values())))
    started = time.perf_counter()
    anchor = min(sequences)
    sequence = sequences[anchor]
    profile = {'schema_version': 1, 'length': length, 'batch_size': batch_size,
        'chunk_size': scorer.chunk_size, 'initial_prefill_tokens': initial_prefill_tokens,
        'backend': 'aggregated_rowwise', 'likelihood_precision': 'native',
        'hardware': {'gpu_name': torch.cuda.get_device_properties(0).name},
        'runtime': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'python': platform.python_version()},
        'sample_anchor_id': anchor, 'repeats': repeats,
        'selection': 'Fixed shape probes on a deterministic input; no assay labels or model effects.',
        'full': [], 'prefill': [], 'blocks': [], 'captures': [], 'restores': [], 'inputs': [],
        'reference_peak_allocated_bytes': 0, 'branch_reserve_bytes': 0}
    meter = NoPhaseMeter()

    def measured(call):
        torch.cuda.synchronize()
        before = time.perf_counter()
        result = call()
        torch.cuda.synchronize()
        return result, max(1e-9, time.perf_counter()-before)

    def sample(call, cleanup=lambda result: None):
        times, peaks = [], []
        for repeat in range(repeats+1):
            check_deadline(deadline)
            torch.cuda.reset_peak_memory_stats()
            result, seconds = measured(call)
            if repeat:
                times.append(seconds); peaks.append(torch.cuda.max_memory_allocated())
            cleanup(result)
            del result
        return {'seconds': statistics.median(times), 'peak_allocated_bytes': int(max(peaks))}

    with torch.inference_mode(), scorer.use_iir_backend('aggregated_rowwise'), scorer.use_likelihood_precision('native'):
        for batch in range(1, batch_size+1):
            def full():
                return scorer.evo.score_sequences([sequence]*batch, batch_size=batch,
                    reduce_method='mean', prepend_bos=False, average_reverse_complement=False)
            profile['full'].append({'batch_size': batch, **sample(full)})
            profile['inputs'].append({'batch_size': batch, **sample(
                lambda: scorer.prepare_batch([sequence]*batch, scorer.evo.tokenizer))})
        ids, _ = scorer.prepare_batch([sequence], scorer.evo.tokenizer)
        initial_lengths = sorted({min(length-1, initial_prefill_tokens, value)
                                  for value in (128, 512, initial_prefill_tokens) if value > 0})
        for first in initial_lengths:
            profile['prefill'].append({'tokens': first, **sample(lambda: scorer._prefill_prefix(
                ids, [first], meter, deadline, initial_prefill_tokens))})
        if any(type(value) is not int or not 0 < value < length for value in extra_prefixes):
            raise ValueError('Additional calibration prefixes must be within the sequence')
        prefixes = sorted({min(length-1, value) for value in
                           (initial_prefill_tokens, length//2, 3*length//4, *extra_prefixes) if value > 0})
        profile['sampled_prefix_lengths'] = prefixes
        for prefix in prefixes:
            check_deadline(deadline)
            gc.collect(); torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            params, last, lp = scorer._prefill_prefix(ids, [prefix], meter, deadline, initial_prefill_tokens)
            profile['reference_peak_allocated_bytes'] = max(profile['reference_peak_allocated_bytes'],
                                                           torch.cuda.max_memory_allocated())
            reference_allocated = torch.cuda.memory_allocated()
            capture_stats = sample(lambda: capture_checkpoint(params, prefix, last, lp))
            checkpoint = capture_checkpoint(params, prefix, last, lp)
            profile['captures'].append({'prefix_length': prefix, **capture_stats})
            tokens_set = sorted({min(length-prefix, scorer.chunk_size, value)
                                 for value in (128, 1024, scorer.chunk_size) if value > 0})
            for batch in range(1, batch_size+1):
                def restored():
                    working = scorer.new_params(batch, length)
                    restore_checkpoint(checkpoint, working, batch, length, torch)
                    if getattr(scorer, 'compact_states', False):
                        from cache_scorer import compact_on_write
                        compact_on_write(working)
                    return working
                profile['restores'].append({'prefix_length': prefix, 'batch_size': batch, **sample(restored)})
                for tokens in tokens_set:
                    seconds, peaks = [], []
                    for repeat in range(repeats+1):
                        check_deadline(deadline)
                        torch.cuda.reset_peak_memory_stats()
                        working = restored()
                        block_ids = ids[:, prefix:prefix+tokens].expand(batch, -1)
                        result, elapsed = measured(lambda: scorer.continue_sequence(
                            block_ids, working, checkpoint.last_logits.expand(batch, -1), meter, deadline))
                        if repeat:
                            seconds.append(elapsed); peaks.append(torch.cuda.max_memory_allocated())
                        del result, working, block_ids
                    peak = int(max(peaks))
                    profile['blocks'].append({'prefix_length': prefix, 'tokens': tokens, 'batch_size': batch,
                        'seconds': statistics.median(seconds), 'peak_allocated_bytes': peak,
                        'snapshot_bytes': checkpoint.tensor_bytes})
                    profile['branch_reserve_bytes'] = max(profile['branch_reserve_bytes'],
                        peak-reference_allocated-checkpoint.tensor_bytes)
            del checkpoint, params, last, lp
        del ids
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    profile['calibration_seconds'] = time.perf_counter()-started
    profile['branch_reserve_bytes'] = max(0, profile['branch_reserve_bytes'])
    profile['note'] = ('Samples fit a runtime estimate; they do not establish GPU-runtime optimality. '
        'Memory is PyTorch allocated memory, not reserved memory or total device usage.')
    return profile


class MemoryAdmissionError(RuntimeError):
    pass


@contextmanager
def snapshot_admission(scorer, costs):
    """Check current allocations plus a measured reserve before snapshot cloning.

    The check is conservative and scoped to serial scoring. It is not an allocator
    arena or a proof of a hard total-VRAM bound; actual trial peaks are verified.
    """
    import cache_scorer
    previous = cache_scorer.capture_checkpoint
    def guarded(params, length, last_logits, prefix_logprobs):
        snapshot = checkpoint_tensor_bytes(params, length, last_logits)
        prospective = (scorer.torch.cuda.memory_allocated() + snapshot
            + costs.profile['branch_reserve_bytes'] + costs.options['memory_margin_bytes'])
        if prospective > costs.options['total_allocated_budget_bytes']:
            raise MemoryAdmissionError('Snapshot admission exceeds the configured allocation budget; '
                'stopped before cloning rather than assuming prefix recomputation uses less memory.')
        return previous(params, length, last_logits, prefix_logprobs)
    cache_scorer.capture_checkpoint = guarded
    try:
        yield
    finally:
        cache_scorer.capture_checkpoint = previous
