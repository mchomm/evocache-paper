"""Checkpoint-and-branch scoring using pinned EvSpark block execution.

No model is loaded on import. Supports the original mutation-centered groups and
common-reference checkpoint bins. Both retain one checkpoint snapshot at a time;
the common-reference path also keeps its canonical reference scan state alive.
"""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import time

from cache_workload import checkpoint_groups, groups_for
from hyena_iir import aggregated_iir_chunk, aggregated_rowwise_iir_chunk

HYENA_KEYS = ('hcl', 'hcm', 'hcs')
STATE_ATTRS = ('fir_state_dict', 'fir_inner_state_dict', 'state_dict')


class BudgetExceeded(RuntimeError):
    pass


def check_deadline(deadline):
    if deadline is not None and time.perf_counter() >= deadline:
        raise BudgetExceeded('Experiment time budget reached')


class CompactStateDict(dict):
    """Materialize state values on assignment rather than retaining large views."""
    def __setitem__(self,key,value):
        super().__setitem__(key,value.clone())


def compact_on_write(params):
    for key in HYENA_KEYS:
        for attr in STATE_ATTRS:
            states=getattr(params[key],attr,None)
            if states is not None and not isinstance(states,CompactStateDict):
                setattr(params[key],attr,CompactStateDict(states))


def compact_hyena(params):
    # A last-position view can otherwise keep the entire FFT trajectory alive.
    for key in HYENA_KEYS:
        for attr in STATE_ATTRS:
            states = getattr(params[key], attr, None)
            if states and not isinstance(states,CompactStateDict):
                setattr(params[key], attr, {i: t.clone() for i, t in states.items()})


@dataclass
class PrefixCheckpoint:
    length: int
    kv: dict
    hyena: dict
    last_logits: object
    prefix_logprobs: object

    @property
    def tensor_bytes(self):
        tensors = list(self.kv.values()) + [self.last_logits]
        tensors += [t for attrs in self.hyena.values() for states in attrs.values() for t in states.values()]
        return sum(t.numel() * t.element_size() for t in tensors)


def capture_checkpoint(params, length, last_logits, prefix_logprobs):
    if any(int(p.seqlen_offset) != length for p in params.values()):
        raise ValueError('Checkpoint offsets disagree')
    return PrefixCheckpoint(length,
        {i: t[:1, :length].clone() for i, t in params['mha'].key_value_memory_dict.items()},
        {k: {a: {i: t[:1].clone() for i, t in getattr(params[k], a, {}).items()}
             for a in STATE_ATTRS} for k in HYENA_KEYS},
        last_logits[:1].clone(), prefix_logprobs[:1].copy())


def checkpoint_tensor_bytes(params, length, last_logits):
    """Size of a prospective snapshot, using views without allocating copies."""
    tensors = [t[:1, :length] for t in params['mha'].key_value_memory_dict.values()]
    tensors += [last_logits[:1]]
    tensors += [t[:1] for key in HYENA_KEYS for attr in STATE_ATTRS
                for t in getattr(params[key], attr, {}).values()]
    return sum(t.numel() * t.element_size() for t in tensors)


def restore_checkpoint(checkpoint, params, batch, max_length, torch):
    if batch < 1 or max_length < checkpoint.length:
        raise ValueError('Invalid restore dimensions')
    mha = params['mha']
    mha.max_batch_size = batch
    mha.key_value_memory_dict = {}
    for layer, saved in checkpoint.kv.items():
        arena = torch.empty((batch, max_length, *saved.shape[2:]), dtype=saved.dtype, device=saved.device)
        arena[:, :checkpoint.length].copy_(saved.expand(batch, *saved.shape[1:]))
        mha.key_value_memory_dict[layer] = arena
    mha.lengths_per_sample = torch.full((batch,), checkpoint.length, dtype=torch.int32,
                                       device=checkpoint.last_logits.device)
    for k in HYENA_KEYS:
        for attr, states in checkpoint.hyena[k].items():
            setattr(params[k], attr, {i: t.expand(batch, *t.shape[1:]).clone() for i, t in states.items()})
    for p in params.values():
        p.seqlen_offset = checkpoint.length


def token_logprobs(logits, targets, torch, precision='native'):
    if logits.shape[:2] != targets.shape:
        raise ValueError('Prediction/target alignment mismatch')
    if precision not in ('native', 'fp32'):
        raise ValueError(f'Unknown likelihood precision: {precision}')
    if precision == 'fp32':
        logits = logits.float()
    # Native mode matches upstream: softmax in logits dtype, then cast gathered values.
    return torch.log_softmax(logits, dim=-1).gather(2, targets.unsqueeze(-1)).squeeze(-1).float().cpu().numpy()


def continuation_logprobs(previous_logits, logits, input_ids, torch, precision='native'):
    # First suffix token (the allele) is predicted by the final PREFIX logits.
    predictions = torch.cat((previous_logits[:, None, :], logits[:, :-1]), dim=1)
    return token_logprobs(predictions, input_ids, torch, precision)


def parallel_iir_chunk(cascade, x1, x2, v, inference_params, dtype, stash=None):
    """EvSpark's state-injection equation with Vortex PARALLEL BF16 rounding.

    EvSpark targets the sequential generation path. Vortex parallel scoring casts
    the convolution result before the D term and postgate, which matters in BF16.
    Keep the state recurrence in FP32, and preserve the parallel output operations.
    This adaptation still requires end-to-end GPU validation.
    """
    import torch
    length = x1.shape[-1]
    hidden, groups = cascade.hidden_size, cascade.hyena_filter_groups
    log_poles, residues = cascade.log_poles.float(), cascade.residues.float()
    if groups > 1 and groups != hidden:
        log_poles = log_poles.repeat_interleave(hidden // groups, 0)
        residues = residues.repeat_interleave(hidden // groups, 0)
    x1v_data = x1 * v
    x1v = x1v_data.float()
    zero_times = torch.arange(length, device=x1.device, dtype=torch.float32)
    initial_times = zero_times + 1
    fft_size = 2 * length
    input_fft = torch.fft.fft(x1v, n=fft_size)
    response_fft = torch.fft.fft((log_poles * zero_times).exp(), n=fft_size)
    zero_response = torch.fft.ifft(input_fft[:, :, None] * response_fft[None], n=fft_size)[..., :length].real
    states = zero_response + inference_params.state_dict[cascade.layer_idx].float()[..., None] * (log_poles * initial_times).exp()[None]
    endpoint = states[..., -1]
    inference_params.state_dict[cascade.layer_idx] = (
        endpoint if getattr(inference_params, '_evocache_keep_views', False) else endpoint.clone())
    if stash is not None:
        stash.s_all[cascade.layer_idx] = states
    convolution = (residues[None, :, :, None] * states).sum(2).to(dtype)
    # Do not promote the D product or move this cast past the addition/postgate.
    return (convolution + x1v_data * cascade.D[None, :, None]) * x2


class PhaseMeter:
    """Stream event times; wall-time trials also include all instrumentation."""
    def __init__(self, torch):
        self.torch, self.events = torch, []

    @contextmanager
    def phase(self, name):
        start, end = self.torch.cuda.Event(enable_timing=True), self.torch.cuda.Event(enable_timing=True)
        start.record()
        try:
            yield
        finally:
            end.record()
            self.events.append((name, start, end))

    def finish(self):
        self.torch.cuda.synchronize()
        result = {}
        for name, start, end in self.events:
            result[name] = result.get(name, 0.) + start.elapsed_time(end) / 1000
        return result


class NoPhaseMeter:
    """No events or per-phase synchronization in performance measurements."""
    def phase(self, name):
        return nullcontext()

    def finish(self):
        return {}


class CachedScorer:
    compact_states = False
    keep_state_views = False

    def __init__(self, evo, chunk_size=512, compact_states=False):
        import torch
        from evo2.scoring import prepare_batch
        from evspark.specdec.block.driver import prefill, block_forward
        from evspark.specdec.block import chunk
        chunk._inner_iir_chunk = parallel_iir_chunk
        self.chunk_module = chunk
        self.iir_backend = 'modal_fft'
        self.likelihood_precision = 'native'
        self.evo, self.torch, self.prepare_batch = evo, torch, prepare_batch
        self.prefill, self.block_forward = prefill, block_forward
        self.chunk_size = chunk_size
        self.compact_states = compact_states
        self.keep_state_views = False
        if chunk_size < 1:
            raise ValueError('chunk size must be positive')

    @contextmanager
    def use_iir_backend(self, name):
        """Scope the pinned EvSpark dispatch patch to a serial scoring call.

        Restore both dispatch and metadata on exceptions. Like the underlying
        model/cache, this scorer is used serially, not from concurrent threads.
        """
        kernels = {
            'modal_fft': parallel_iir_chunk,
            'aggregated_fft': aggregated_iir_chunk,
            'aggregated_rowwise': aggregated_rowwise_iir_chunk,
        }
        if name not in kernels:
            raise ValueError(f'Unknown IIR backend: {name}')
        previous_kernel = self.chunk_module._inner_iir_chunk
        previous_name = self.iir_backend
        self.chunk_module._inner_iir_chunk = kernels[name]
        self.iir_backend = name
        try:
            yield
        finally:
            self.chunk_module._inner_iir_chunk = previous_kernel
            self.iir_backend = previous_name

    @contextmanager
    def use_storage_mode(self, mode):
        if mode not in ('production', 'retained_views'):
            raise ValueError(f'Unknown state storage mode: {mode}')
        if mode == 'production':
            yield
            return
        previous = self.compact_states, self.keep_state_views
        self.compact_states, self.keep_state_views = False, True
        try:
            yield
        finally:
            self.compact_states, self.keep_state_views = previous

    @contextmanager
    def use_likelihood_precision(self, precision):
        if precision not in ('native', 'fp32'):
            raise ValueError(f'Unknown likelihood precision: {precision}')
        previous = getattr(self, 'likelihood_precision', 'native')
        self.likelihood_precision = precision
        try:
            yield
        finally:
            self.likelihood_precision = previous

    def new_params(self, batch, length):
        model = self.evo.model
        previous = model.config.get('max_batch_size', 1)
        try:
            model.config.max_batch_size = batch
            params=model.initialize_inference_params(max_seqlen=length)
            if self.compact_states:
                compact_on_write(params)
            if self.keep_state_views:
                for key in HYENA_KEYS:
                    params[key]._evocache_keep_views = True
            return params
        finally:
            model.config.max_batch_size = previous

    def continue_sequence(self, ids, params, last_logits, meter, deadline, return_last=False,
                          phase='suffix_forward_and_state_compaction'):
        pieces = []
        for start in range(0, ids.shape[1], self.chunk_size):
            check_deadline(deadline)
            chunk = ids[:, start:start + self.chunk_size]
            with meter.phase(phase):
                logits = self.block_forward(self.evo.model, chunk, params)
                if logits.shape[:2] != chunk.shape:
                    raise ValueError('Continuation silently truncated tokens')
                if not self.keep_state_views:
                    compact_hyena(params)
            with meter.phase('likelihood_reduction_and_transfer'):
                pieces.append(continuation_logprobs(last_logits, logits, chunk, self.torch,
                    getattr(self, 'likelihood_precision', 'native')))
                last_logits = logits[:, -1].clone()
            del logits
        import numpy as np
        values = np.concatenate(pieces, axis=1) if pieces else np.empty((ids.shape[0],0),dtype=np.float32)
        return (values,last_logits) if return_last else values

    def _prefill_prefix(self, ids, boundaries, meter, deadline, initial_prefill_tokens=None, *,
                        continuation_phase='anchor_continuation'):
        """Advance a fresh scan through the requested prefix boundaries."""
        torch = self.torch
        first = boundaries[0]
        if initial_prefill_tokens is not None:
            if isinstance(initial_prefill_tokens, bool) or not isinstance(initial_prefill_tokens, int) or initial_prefill_tokens < 1:
                raise ValueError('initial_prefill_tokens must be a positive integer')
            # Native prefill builds a batch-by-mode FFT history even when the
            # continuation backend only needs an ending state. Bound that first
            # allocation; reach the requested checkpoint through block_forward.
            first = min(first, initial_prefill_tokens)
        with meter.phase('prefix_forward_and_state_compaction'):
            params = self.new_params(ids.shape[0],ids.shape[1])
            logits = self.prefill(self.evo.model,ids[:,:first],params)
            if not self.keep_state_views:
                compact_hyena(params)
        with meter.phase('likelihood_reduction_and_transfer'):
            pieces = [token_logprobs(logits[:,:-1],ids[:,1:first],torch,
                getattr(self, 'likelihood_precision', 'native'))]
            last = logits[:,-1].clone()
        del logits
        previous = first
        for boundary in boundaries:
            if boundary <= first:
                continue
            values, last = self.continue_sequence(ids[:, previous:boundary], params, last, meter,
                                                 deadline, return_last=True, phase=continuation_phase)
            pieces.append(values)
            previous = boundary
        import numpy as np
        return params,last,np.concatenate(pieces,axis=1)

    def score_shared_reference(self, sequences, pairs, checkpoint_spacing=1024,
                               reference_checkpoints=None, reuse=True, batch_size=4,
                               deadline=None, profile_phases=False, first_checkpoint=0,
                               initial_prefill_tokens=None, max_checkpoint_bytes=None):
        """Scan each reference once and branch independent SNVs from checkpoint bins.

        Only one saved checkpoint and the live reference scan are resident. The
        recompute control follows identical prefix boundaries for each branch
        batch, separating state reuse from full-versus-split numerical drift.
        """
        import numpy as np
        torch = self.torch
        if batch_size < 1:
            raise ValueError('batch size must be positive')
        groups = checkpoint_groups(sequences,pairs,checkpoint_spacing,first_checkpoint)
        meter = PhaseMeter(torch) if profile_phases else NoPhaseMeter()
        scores = {}
        stats = {'checkpoint_policy':'stream_reference_one_checkpoint_at_a_time',
            'checkpoint_spacing':checkpoint_spacing,'first_checkpoint':first_checkpoint,'suffix_chunk_size':self.chunk_size,
            'initial_prefill_tokens':initial_prefill_tokens,
            'reference_scan_count':0,'reference_tokens_evaluated':0,
            'prefix_tokens_evaluated':0,'suffix_tokens_evaluated':0,
            'checkpoint_count':0,'restore_count':0,'cache_hits':0,'branch_batch_sizes':[],
            'snapshot_budget_rejections':0, 'captured_prefix_lengths':[],
            'captured_tensor_bytes':0, 'restored_tensor_bytes':0,
            'max_checkpoint_gpu_tensor_bytes':0,'max_checkpoint_host_logprob_bytes':0,
            'phase_profiling_enabled':profile_phases,'state_compaction':('retained_views' if self.keep_state_views
                else 'on_assignment' if self.compact_states else 'after_model_forward')}
        with torch.inference_mode():
            for ref in sorted({g['reference_id'] for g in groups}):
                by_offset = {g['offset']:g for g in groups if g['reference_id']==ref}
                boundaries = sorted(reference_checkpoints[ref] if reference_checkpoints else by_offset)
                length = len(sequences[ref])
                if (not boundaries or boundaries[0]<1 or boundaries[-1]>=length
                        or len(set(boundaries))!=len(boundaries) or not set(by_offset)<=set(boundaries)):
                    raise ValueError('Invalid reference checkpoint boundaries')
                with meter.phase('tokenization_and_input_transfer'):
                    ref_ids,_ = self.prepare_batch([sequences[ref]],self.evo.tokenizer)
                ref_params, ref_last, ref_lp = self._prefill_prefix(
                    ref_ids, boundaries[:1], meter, deadline, initial_prefill_tokens)
                stats['reference_scan_count'] += 1
                previous = boundaries[0]
                for index,offset in enumerate(boundaries):
                    check_deadline(deadline)
                    if index:
                        lp,ref_last = self.continue_sequence(ref_ids[:,previous:offset],ref_params,
                            ref_last,meter,deadline,return_last=True, phase='anchor_continuation')
                        ref_lp = np.concatenate((ref_lp,lp),axis=1)
                        previous = offset
                    group = by_offset.get(offset)
                    if group is None:
                        continue
                    checkpoint = None
                    reuse_group = reuse
                    if reuse_group and max_checkpoint_bytes is not None:
                        if checkpoint_tensor_bytes(ref_params, offset, ref_last) > max_checkpoint_bytes:
                            reuse_group = False
                            stats['snapshot_budget_rejections'] += 1
                    if reuse_group:
                        with meter.phase('checkpoint_capture'):
                            checkpoint = capture_checkpoint(ref_params,offset,ref_last,ref_lp)
                        stats['checkpoint_count'] += 1
                        stats['captured_prefix_lengths'].append(offset)
                        stats['captured_tensor_bytes'] += checkpoint.tensor_bytes
                        stats['max_checkpoint_gpu_tensor_bytes'] = max(stats['max_checkpoint_gpu_tensor_bytes'],checkpoint.tensor_bytes)
                        stats['max_checkpoint_host_logprob_bytes'] = max(stats['max_checkpoint_host_logprob_bytes'],checkpoint.prefix_logprobs.nbytes)
                    for start in range(0,len(group['names']),batch_size):
                        check_deadline(deadline)
                        names = group['names'][start:start+batch_size]
                        batch = len(names)
                        stats['branch_batch_sizes'].append(batch)
                        with meter.phase('tokenization_and_input_transfer'):
                            ids,_ = self.prepare_batch([sequences[n] for n in names],self.evo.tokenizer)
                        if reuse_group:
                            with meter.phase('checkpoint_restore_and_arena_allocation'):
                                params = self.new_params(batch,length)
                                restore_checkpoint(checkpoint,params,batch,length,torch)
                                if getattr(self,'compact_states',False):
                                    compact_on_write(params)
                                last = checkpoint.last_logits.expand(batch,-1)
                                prefix_lp = np.repeat(checkpoint.prefix_logprobs,batch,axis=0)
                            stats['restore_count'] += 1
                            stats['restored_tensor_bytes'] += batch*(checkpoint.tensor_bytes
                                - checkpoint.last_logits.numel()*checkpoint.last_logits.element_size())
                            stats['cache_hits'] += batch
                        else:
                            params, last, prefix_lp = self._prefill_prefix(
                                ids, boundaries[:index+1], meter, deadline, initial_prefill_tokens,
                                continuation_phase='branch_prefix_recomputation')
                            stats['prefix_tokens_evaluated'] += batch*offset
                        suffix_lp = self.continue_sequence(ids[:,offset:],params,last,meter,deadline)
                        full_lp = np.concatenate((prefix_lp,suffix_lp),axis=1)
                        if full_lp.shape != (batch,length-1):
                            raise ValueError('Every base except the first must be scored exactly once')
                        scores.update(zip(names,map(float,np.mean(full_lp,axis=1)),strict=True))
                        stats['suffix_tokens_evaluated'] += batch*(length-offset)
                        del params,last,prefix_lp,suffix_lp,full_lp,ids
                    del checkpoint
                tail,ref_last = self.continue_sequence(ref_ids[:,boundaries[-1]:],ref_params,
                    ref_last,meter,deadline,return_last=True, phase='anchor_continuation')
                full_ref_lp = np.concatenate((ref_lp,tail),axis=1)
                if full_ref_lp.shape != (1,length-1):
                    raise ValueError('Reference likelihood accounting mismatch')
                scores[ref] = float(np.mean(full_ref_lp[0]))
                stats['reference_tokens_evaluated'] += length
                del ref_params,ref_last,ref_ids,ref_lp,tail,full_ref_lp
        stats['phase_cuda_event_seconds'] = meter.finish()
        if profile_phases:
            stats['phase_attribution_version'] = 2
        stats['iir_backend'] = getattr(self,'iir_backend','modal_fft')
        stats['likelihood_precision'] = getattr(self, 'likelihood_precision', 'native')
        stats['total_model_input_tokens'] = sum(stats[k] for k in
            ('reference_tokens_evaluated','prefix_tokens_evaluated','suffix_tokens_evaluated'))
        if set(scores)!=set(sequences):
            raise ValueError('Scorer did not score exactly the required reference and mutant sequences')
        return scores,stats

    def score(self, sequences, pairs, reuse=True, batch_size=4, deadline=None, profile_phases=True):
        import numpy as np
        torch = self.torch
        meter = PhaseMeter(torch) if profile_phases else NoPhaseMeter()
        scores = {}
        stats = {'checkpoint_count': 0, 'restore_count': 0, 'cache_hits': 0,
                 'max_checkpoint_gpu_tensor_bytes': 0, 'max_checkpoint_host_logprob_bytes': 0,
                 'prefix_tokens_evaluated': 0, 'suffix_tokens_evaluated': 0,
                 'checkpoint_policy': 'one_group_at_a_time_no_cross_group_retention',
                 'suffix_chunk_size': self.chunk_size, 'branch_batch_sizes': []}
        stats['phase_profiling_enabled'] = profile_phases
        stats['state_compaction'] = 'on_assignment' if getattr(self,'compact_states',False) else 'after_model_forward'
        with torch.inference_mode():
            for group in groups_for(sequences, pairs):
                check_deadline(deadline)
                names, offset = group['names'], group['offset']
                length = len(sequences[names[0]])
                checkpoint = None
                for start in range(0, len(names), batch_size):
                    batch_names = names[start:start + batch_size]
                    with meter.phase('tokenization_and_input_transfer'):
                        ids, _ = self.prepare_batch([sequences[n] for n in batch_names], self.evo.tokenizer)
                    batch = len(batch_names)
                    stats['branch_batch_sizes'].append(batch)
                    if not reuse or checkpoint is None:
                        prefix_ids = ids[:1, :offset] if reuse else ids[:, :offset]
                        with meter.phase('prefix_forward_and_state_compaction'):
                            params = self.new_params(prefix_ids.shape[0], length)
                            logits = self.prefill(self.evo.model, prefix_ids, params)
                            compact_hyena(params)
                        with meter.phase('likelihood_reduction_and_transfer'):
                            prefix_lp = token_logprobs(logits[:, :-1], prefix_ids[:, 1:], torch,
                                getattr(self, 'likelihood_precision', 'native'))
                            last = logits[:, -1].clone()
                        del logits
                        stats['prefix_tokens_evaluated'] += prefix_ids.numel()
                        if reuse:
                            with meter.phase('checkpoint_capture'):
                                checkpoint = capture_checkpoint(params, offset, last, prefix_lp)
                            stats['checkpoint_count'] += 1
                            stats['max_checkpoint_gpu_tensor_bytes'] = max(stats['max_checkpoint_gpu_tensor_bytes'], checkpoint.tensor_bytes)
                            stats['max_checkpoint_host_logprob_bytes'] = max(stats['max_checkpoint_host_logprob_bytes'], checkpoint.prefix_logprobs.nbytes)
                            del params, last, prefix_lp
                    if reuse:
                        with meter.phase('checkpoint_restore_and_arena_allocation'):
                            params = self.new_params(batch, length)
                            restore_checkpoint(checkpoint, params, batch, length, torch)
                            if getattr(self,'compact_states',False):
                                compact_on_write(params)
                            last = checkpoint.last_logits.expand(batch, -1)
                            prefix_lp = np.repeat(checkpoint.prefix_logprobs, batch, axis=0)
                        stats['restore_count'] += 1
                        stats['cache_hits'] += batch - (1 if start == 0 else 0)
                    suffix_lp = self.continue_sequence(ids[:, offset:], params, last, meter, deadline)
                    with meter.phase('likelihood_reduction_and_transfer'):
                        full_lp = np.concatenate((prefix_lp, suffix_lp), axis=1)
                        if full_lp.shape != (batch, length - 1):
                            raise ValueError('Every base except the first must be scored exactly once')
                        scores.update(zip(batch_names, map(float, np.mean(full_lp, axis=1)), strict=True))
                    stats['suffix_tokens_evaluated'] += batch * (length - offset)
                    del params, ids, last, prefix_lp, suffix_lp, full_lp
                del checkpoint
        stats['phase_cuda_event_seconds'] = meter.finish()
        stats['iir_backend'] = getattr(self,'iir_backend','modal_fft')
        stats['likelihood_precision'] = getattr(self, 'likelihood_precision', 'native')
        if set(scores) != set(sequences):
            raise ValueError('Cached scorer did not score exactly the required unique sequences')
        return scores, stats
