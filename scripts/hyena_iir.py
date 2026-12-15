"""Endpoint-only Hyena IIR execution without batch-by-mode state trajectories.

No Torch/CUDA initialization occurs on import. The existing modal-FFT path is
retained in cache_scorer.py as the experimental control.
"""

IIR_BACKEND_LABELS = {
    'modal_fft': 'History',
    'aggregated_fft': 'Aggregated',
    'aggregated_rowwise': 'Per-sequence state',
}

IIR_BACKEND_CONTROLS = {
    'aggregated_fft': 'modal_fft',
    'aggregated_rowwise': 'aggregated_fft',
}


def ending_state(u, powers, initial, log_poles, per_sequence=False):
    """Use identical FP32 reduction shapes across batch sizes when requested."""
    import torch
    reversed_input = u.flip(-1)
    basis = powers.transpose(1, 2)
    decay = (log_poles.squeeze(-1) * u.shape[-1]).exp()[None]
    if per_sequence:
        rows = []
        for index in range(u.shape[0]):
            dot = torch.bmm(reversed_input[index:index + 1].permute(1, 0, 2), basis).permute(1, 0, 2)
            rows.append(dot + initial[index:index + 1] * decay)
        return torch.cat(rows, dim=0)
    dot = torch.bmm(reversed_input.permute(1, 0, 2), basis).permute(1, 0, 2)
    return dot + initial * decay


def aggregated_iir_chunk(cascade, x1, x2, v, inference_params, dtype, stash=None, *, per_sequence_state=False):
    """Compute convolution outputs and final modal states with real FFTs/BMMs.

    For u[t] = x1[t]*v[t], pole a and residue r:
      s[t] = a*s[t-1] + u[t]
      z[t] = sum_modes r*s[t]
    Thus the zero-state output uses h[t] = sum_modes r*a**t, the initial
    response is sum_modes r*a**(t+1)*s[-1], and the ending state is
    a**L*s[-1] + sum_j a**(L-1-j)*u[j].

    Powers have shape [hidden, modes, time]; outputs [batch, hidden, time].
    No [batch, hidden, modes, time] state tensor or modal complex FFT is built.
    Reordered FP32 reductions are mathematically equivalent, not bitwise equal
    to modal FFT; end-to-end likelihood drift must be measured on GPU.
    """
    if stash is not None:
        raise ValueError('aggregated_fft supports endpoint checkpoints; per-token rollback requires modal_fft')
    import torch
    length = x1.shape[-1]
    hidden, groups = cascade.hidden_size, cascade.hyena_filter_groups
    log_poles, residues = cascade.log_poles.float(), cascade.residues.float()
    if groups > 1 and groups != hidden:
        log_poles = log_poles.repeat_interleave(hidden // groups,0)
        residues = residues.repeat_interleave(hidden // groups,0)
    initial = inference_params.state_dict[cascade.layer_idx].float()
    u_data = x1*v
    u = u_data.float()
    times = torch.arange(length,device=u.device,dtype=torch.float32)
    powers = (log_poles*times).exp()
    # Contract modes before FFT; BMM avoids broadcasted modal trajectories.
    kernel = torch.bmm(residues[:,None,:],powers).squeeze(1)
    fft_size = 2*length
    response = torch.fft.irfft(torch.fft.rfft(u,n=fft_size)*
        torch.fft.rfft(kernel,n=fft_size)[None],n=fft_size)[...,:length]
    weighted_initial = initial*residues[None]*log_poles.squeeze(-1).exp()[None]
    initial_response = torch.bmm(weighted_initial.permute(1,0,2),powers).permute(1,0,2)
    convolution = (response+initial_response).to(dtype)
    del response, initial_response, weighted_initial, kernel
    # Reverse the input, not the much larger mode-by-time basis.
    inference_params.state_dict[cascade.layer_idx] = ending_state(
        u, powers, initial, log_poles, per_sequence=per_sequence_state)
    # Preserve the original BF16 cast, D-add and postgate order.
    return (convolution+u_data*cascade.D[None,:,None])*x2


def aggregated_rowwise_iir_chunk(cascade, x1, x2, v, inference_params, dtype, stash=None):
    """Aggregate outputs in a batch and calculate ending states one row at a time."""
    return aggregated_iir_chunk(
        cascade, x1, x2, v, inference_params, dtype, stash,
        per_sequence_state=True)
