"""BioNeMo 2.6 adapter: NVIDIA model/kernels, existing Vortex 7B weights.

No copies or changes to NVIDIA's model implementation. The pure tensor mapping
functions come from the pinned NVIDIA recipe already downloaded to external/.
We load just those definitions, avoiding its unrelated Megatron Bridge imports.
NeMo and MBridge share these parameter names; strict target validation is required
before loading, because framework versions can differ.
"""
import ast
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

from benchmark_utils import file_hash

ROOT = Path(__file__).resolve().parents[1]
MAPPING_FUNCTIONS = {
    'load_vortex_state_dict', '_merge_fc1', '_nextafter_n', '_invert_log_poles',
    '_compute_initial_medium_decay', '_invert_medium_filter', '_required_mbridge_keys',
    '_validate_rotary_frequencies', 'vortex_to_mbridge_state_dict',
    '_convert_hyena_layer', '_convert_attention_layer', '_convert_mlp',
}


def load_mapping(model_config, torch):
    """Reuse only checksum-verified, self-contained tensor conversion functions."""
    import codecs
    from io import BytesIO
    from collections.abc import Mapping
    path = ROOT / model_config['mapping_source']
    if file_hash(path) != model_config['mapping_source_sha256']:
        raise ValueError('NVIDIA tensor mapping source changed; review before changing its checksum')
    tree = ast.parse(path.read_text(), filename=str(path))
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in MAPPING_FUNCTIONS]
    if {n.name for n in functions} != MAPPING_FUNCTIONS:
        raise ValueError('Pinned NVIDIA mapping is missing expected tensor functions')
    # Postponed annotations avoid importing MBridge just for its provider type.
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    program = ast.fix_missing_locations(ast.Module(body=[future, *functions], type_ignores=[]))
    namespace = {'torch': torch, 'OrderedDict': OrderedDict, 'Mapping': Mapping,
                 'BytesIO': BytesIO, 'codecs': codecs,
                 '_FP32_SUFFIXES': frozenset({'h', 'decay', 'gamma', 'R', 'p'})}
    exec(compile(program, str(path), 'exec'), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in MAPPING_FUNCTIONS})


def source_geometry(path):
    import yaml
    config = yaml.safe_load(Path(path).read_text())
    symbols = {}
    for field, symbol in [('hcs_layer_idxs', 'S'), ('hcm_layer_idxs', 'D'),
                          ('hcl_layer_idxs', 'H'), ('attn_layer_idxs', '*')]:
        for index in config[field]:
            if index in symbols:
                raise ValueError('Duplicate layer in source model configuration')
            symbols[index] = symbol
    if set(symbols) != set(range(config['num_layers'])):
        raise ValueError('Incomplete source model layer pattern')
    return config, ''.join(symbols[i] for i in range(config['num_layers']))


def mapping_provider(source, pattern, torch):
    """Geometry of the source model, independent of the installed NVIDIA version."""
    return SimpleNamespace(hybrid_override_pattern=pattern, hidden_size=source['hidden_size'],
        num_attention_heads=source['num_attention_heads'], ffn_hidden_size=source['inner_mlp_size'],
        num_groups_hyena=source['hcl_filter_groups'],
        num_groups_hyena_medium=source['hcm_filter_groups'],
        hyena_medium_conv_len=source['hcm_filter_length'],
        rotary_base=source['rotary_emb_base'], params_dtype=torch.bfloat16)


def validate_target_state(target, converted):
    """Reject missing/unexpected tensors or shape/dtype changes; permit TE metadata only."""
    converted = OrderedDict(converted)
    if ('output_layer.weight' in target and 'output_layer.weight' not in converted
            and 'embedding.word_embeddings.weight' in converted):
        converted['output_layer.weight'] = converted['embedding.word_embeddings.weight']
    missing = [k for k in target if k not in converted and not k.endswith('_extra_state')]
    unexpected = [k for k in converted if k not in target]
    incompatible = []
    for key in sorted(target.keys() & converted.keys()):
        a, b = target[key], converted[key]
        if a.shape != b.shape or a.dtype != b.dtype:
            incompatible.append((key, str(a.shape), str(b.shape), str(a.dtype), str(b.dtype)))
    if missing or unexpected or incompatible:
        raise ValueError(f'Converted checkpoint incompatible with NVIDIA model: missing={missing[:12]}, '
                         f'unexpected={unexpected[:12]}, shape/dtype count={len(incompatible)}: {incompatible[:24]}')
    # Retain fresh, non-FP8 TE metadata from the initialized BF16 model.
    for key, value in target.items():
        if key.endswith('_extra_state'):
            converted[key] = value
    return converted


def align_conv_bias_precision(target, converted, torch):
    """Match NeMo 2.6's FP32 direct terms without changing BF16 weight values.

    The newer NVIDIA mapping produces BF16 conv_bias tensors, but NeMo 2.6
    allocates this specific parameter in FP32. Widen only this named parameter;
    all other shape/dtype mismatches still fail strict validation.
    """
    aligned = OrderedDict(converted)
    promotions = []
    for key in sorted(target.keys() & converted.keys()):
        expected, value = target[key], converted[key]
        if (key.endswith('.mixer.mixer.conv_bias') and expected.dtype == torch.float32
                and value.dtype == torch.bfloat16 and expected.shape == value.shape):
            widened = value.float()
            if not torch.equal(widened.to(value.dtype), value):
                raise ValueError(f'Convolution direct term did not widen exactly: {key}')
            aligned[key] = widened
            promotions.append({'parameter': key, 'source_dtype': str(value.dtype),
                               'target_dtype': str(widened.dtype), 'values_preserved_exactly': True})
    return aligned, promotions


def close_distributed(torch, parallel_state=None):
    """Also clean up if initialization fails before the scorer is returned."""
    if not torch.distributed.is_initialized():
        return
    if parallel_state is None:
        from megatron.core import parallel_state
    try:
        if parallel_state.model_parallel_is_initialized():
            parallel_state.destroy_model_parallel()
    finally:
        torch.distributed.destroy_process_group()


def audit_filters(source_state, converted, pattern, torch):
    """Ensure reparameterizing NVIDIA filters preserves the effective FP32 weights."""
    result = []
    for index, symbol in enumerate(pattern):
        src, dst = f'blocks.{index}.filter', f'decoder.layers.{index}.mixer.mixer.filter'
        if symbol == 'D':
            expected = source_state[src + '.h'].float().squeeze(1)
            actual = converted[dst + '.h'] * converted[dst + '.decay']
        elif symbol == 'H':
            expected = source_state[src + '.log_poles'].float().squeeze(-1)
            actual = -(converted[dst + '.p'].exp() * converted[dst + '.gamma'].exp())
            if not torch.equal(source_state[src + '.residues'].float(), converted[dst + '.R']):
                raise ValueError(f'Residues changed in layer {index}')
        else:
            continue
        if not torch.equal(expected, actual):
            raise ValueError(f'Effective Hyena filter changed during conversion in layer {index}')
        source_direct = source_state[src + '.D'].float()
        target_direct = converted[f'decoder.layers.{index}.mixer.mixer.conv_bias'].float()
        if not torch.equal(source_direct, target_direct):
            raise ValueError(f'Hyena direct term changed during conversion in layer {index}')
        result.append({'layer': index, 'symbol': symbol, 'effective_fp32_parameters_exact': True,
                       'direct_term_values_exact': True})
    return result


def runtime_check(model_config):
    """Import/configuration checks only; safe to run without a GPU allocation."""
    from bionemo.evo2.run.predict import HYENA_MODEL_OPTIONS, HyenaPredictor
    from nemo.collections.nlp.modules.common.tokenizer_utils import get_nmt_tokenizer
    import torch
    import transformer_engine
    name = model_config['nemo_model_size']
    if name not in HYENA_MODEL_OPTIONS:
        raise ValueError(f'NVIDIA model option {name} missing; available: {sorted(HYENA_MODEL_OPTIONS)}')
    ready, geometry = configure_nvidia(model_config, 8192, HYENA_MODEL_OPTIONS, torch)
    tokenizer = get_nmt_tokenizer('byte-level')
    if tokenizer.vocab_size != 512:
        raise ValueError('NVIDIA tokenizer vocabulary differs from the existing 512-token model')
    for base in 'ACGTN':
        if tokenizer.text_to_ids(base) != [ord(base)]:
            raise ValueError('NVIDIA tokenizer differs from the existing nucleotide token IDs')
    return {'model_option': name, 'torch': torch.__version__, 'cuda': torch.version.cuda,
            'transformer_engine': transformer_engine.__version__,
            'predictor_class': HyenaPredictor.__name__, 'tokenizer_import': get_nmt_tokenizer.__name__,
            'geometry': geometry, 'rotary_interpolation': ready.seq_len_interpolation_factor}


def configure_nvidia(config, sequence_length, model_options, torch):
    source, pattern = source_geometry(ROOT / config['source_config'])
    provider = mapping_provider(source, pattern, torch)
    target = model_options[config['nemo_model_size']]()
    geometry = {'hidden_size': provider.hidden_size, 'num_layers': len(pattern),
                'num_attention_heads': provider.num_attention_heads,
                'ffn_hidden_size': provider.ffn_hidden_size, 'hybrid_override_pattern': pattern,
                'rotary_base': provider.rotary_base,
                'num_groups_hyena': source['hcl_filter_groups'],
                'num_groups_hyena_medium': source['hcm_filter_groups'],
                'num_groups_hyena_short': source['hcs_filter_groups'],
                'layernorm_epsilon': source['eps'], 'normalization': 'RMSNorm',
                'position_embedding_type': 'rope', 'rotary_percent': 1.0,
                'gated_linear_unit': True,
                'remove_activation_post_first_layer': source['evo2_style_activations']}
    for name, expected in geometry.items():
        if getattr(target, name, None) != expected:
            raise ValueError(f'NVIDIA {name}={getattr(target, name, None)!r}; expected {expected!r}')
    # Some NVIDIA releases leave interpolation unset and supply it in predict_evo2.
    # Supply the source checkpoint's value explicitly, independently of that default.
    if not hasattr(target, 'seq_len_interpolation_factor'):
        raise ValueError('NVIDIA config lacks rotary position interpolation support')
    target.seq_len_interpolation_factor = source['rotary_emb_scaling_factor']
    target.params_dtype = torch.bfloat16
    target.pipeline_dtype = torch.bfloat16
    target.bf16 = True
    target.fp16 = False
    target.seq_length = sequence_length
    target.sequence_parallel = False
    target.vortex_style_fp8 = False
    target.hidden_dropout = 0.0
    target.attention_dropout = 0.0
    return target, geometry


class NvidiaScorer:
    def __init__(self, config, sequence_length, rendezvous, seed=42, audit_path=None, scoring_path='direct'):
        import torch
        from bionemo.evo2.run.predict import (HYENA_MODEL_OPTIONS, HyenaPredictor,
                                             hyena_predict_forward_step, hyena_predict_data_step)
        from nemo.collections.nlp.modules.common.tokenizer_utils import get_nmt_tokenizer
        from megatron.core import parallel_state
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

        self.torch = torch
        if scoring_path not in ('direct', 'official'):
            raise ValueError('Unknown NVIDIA scoring path')
        self.scoring_path = scoring_path
        self.precision_plugin = None
        runtime_check(config)
        torch.cuda.set_device(0)
        torch.distributed.init_process_group(backend='nccl', init_method=Path(rendezvous).resolve().as_uri(),
                                             rank=0, world_size=1)
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
        model_parallel_cuda_manual_seed(seed)
        source, pattern = source_geometry(ROOT / config['source_config'])
        provider = mapping_provider(source, pattern, torch)
        model_config, geometry = configure_nvidia(config, sequence_length, HYENA_MODEL_OPTIONS, torch)
        if scoring_path == 'official':
            from nemo import lightning as nl
            from nemo.lightning.pytorch.plugins.mixed_precision import update_config_with_dtype_overrides
            self.precision_plugin = nl.MegatronMixedPrecision(precision='bf16-mixed', params_dtype=torch.bfloat16,
                fp8=None, fp8_amax_history_len=1, fp8_amax_compute_algo='most_recent')
            update_config_with_dtype_overrides(self.precision_plugin.dtype_config, model_config)
            model_config.forward_step_fn = hyena_predict_forward_step
            model_config.data_step_fn = hyena_predict_data_step
        interpolation = source['rotary_emb_scaling_factor']
        self.tokenizer = get_nmt_tokenizer('byte-level')
        for base in 'ACGTN':
            if self.tokenizer.text_to_ids(base) != [ord(base)]:
                raise ValueError('NVIDIA tokenizer does not match existing nucleotide token IDs')
        self.wrapper = HyenaPredictor(model_config, tokenizer=self.tokenizer,
            output_log_prob_seqs=scoring_path == 'official', log_prob_collapse_option='mean')
        self.wrapper.configure_model()
        self.model = self.wrapper.module
        mapping = load_mapping(config, torch)
        source_state = mapping.load_vortex_state_dict(ROOT / config['checkpoint'])
        converted = mapping.vortex_to_mbridge_state_dict(source_state, provider, te_enabled=True)
        target = self.model.state_dict()
        converted, promotions = align_conv_bias_precision(target, converted, torch)
        filters = audit_filters(source_state, converted, pattern, torch)
        self.audit = {'source_checkpoint_sha256': config['sha256'], 'geometry': geometry,
            'rotary_interpolation': interpolation, 'filters': filters,
            'fp32_direct_term_promotions': promotions, 'strict_state_load': False,
            'target_tensors': {k: {'shape': list(v.shape), 'dtype': str(v.dtype)}
                               for k, v in target.items() if hasattr(v, 'shape')},
            'conversion': 'NVIDIA Vortex tensor mapping; loaded in memory, no substitute checkpoint',
            'model_config': {k: str(v) for k, v in vars(model_config).items()},
            'forward': 'BioNeMo/NeMo native Hyena module; single GPU; no Lightning prediction loop',
            'fp8': False}
        from benchmark_utils import write_json
        if audit_path is not None:
            write_json(audit_path, self.audit)
        weights = validate_target_state(target, converted)
        self.model.load_state_dict(weights, strict=True)
        self.audit.update(loaded_tensor_count=len(converted), strict_state_load=True)
        if scoring_path == 'official':
            before = {k: str(v.dtype) for k, v in self.model.named_parameters()}
            # This is NVIDIA's own precision-plugin conversion. It intentionally
            # controls parameter casting and promotes last-stage logits to FP32.
            self.wrapper = self.precision_plugin.convert_module(self.wrapper)
            self.model = self.wrapper.module
            after = {k.removeprefix('module.'): str(v.dtype) for k, v in self.model.named_parameters()}
            self.audit['official_precision_wrapper'] = type(self.model).__name__
            self.audit['parameter_dtype_changes'] = [
                {'parameter': k, 'before': dtype, 'after': after[k]}
                for k, dtype in before.items() if k in after and dtype != after[k]]
            self.audit['forward'] = 'NVIDIA HyenaPredictor.predict_step with MegatronMixedPrecision plugin'
            self.audit['precision_note'] = ('Official plugin may round FP32 filter parameters to BF16; '
                                           'these changes are recorded, not assumed value preserving.')
        self.audit['scoring_path'] = scoring_path
        if audit_path is not None:
            write_json(audit_path, self.audit)
        del source_state, weights, converted, target
        self.model.cuda().eval()
        self.wrapper.eval()

    def score(self, sequences, batch_size, precision='native', deadline=None):
        from cache_scorer import check_deadline, token_logprobs
        torch = self.torch
        official = getattr(self, 'scoring_path', 'direct') == 'official'
        if official and precision != 'fp32':
            raise ValueError('Official prediction consumes FP32 logits from the NVIDIA precision wrapper')
        names = list(sequences)
        scores = {}
        raw_dtypes = set()
        context = self.precision_plugin.forward_context() if official else torch.autocast('cuda', dtype=torch.bfloat16)
        with torch.inference_mode(), context:
            for start in range(0, len(names), batch_size):
                check_deadline(deadline)
                selected = names[start:start + batch_size]
                ids = torch.tensor([self.tokenizer.text_to_ids(sequences[n]) for n in selected],
                                   dtype=torch.long, device='cuda')
                positions = torch.arange(ids.shape[1], device='cuda').expand_as(ids)
                if official:
                    batch = {'tokens': ids, 'position_ids': positions, 'attention_mask': None,
                        'loss_mask': torch.ones_like(ids, dtype=torch.float32),
                        'seq_idx': torch.arange(len(selected), device='cuda')}
                    # Observe actual wrapper logits once during the first warmup.
                    # Remove the hook immediately; timed trials have no hooks.
                    if not getattr(self, 'official_output_dtype', None):
                        observed=[]
                        handle=self.model.register_forward_hook(lambda module, inputs, result: observed.append(str(result.dtype)))
                        try:
                            output=self.wrapper.predict_step(batch)
                        finally:
                            handle.remove()
                        if observed != ['torch.float32']:
                            raise ValueError(f'Official NVIDIA wrapper returned unexpected logit dtype: {observed}')
                        self.official_output_dtype=observed[0]
                    else:
                        output = self.wrapper.predict_step(batch)
                    values = output['log_probs_seqs'].float().tolist()
                    if len(values) != len(selected):
                        raise ValueError('Official NVIDIA prediction returned a wrong batch size')
                    scores.update(zip(selected, map(float, values), strict=True))
                    raw_dtypes.add(self.official_output_dtype)
                    del ids, positions, batch, output, values
                    continue
                logits = self.model(input_ids=ids, position_ids=positions, attention_mask=None)
                if not isinstance(logits, torch.Tensor) or logits.shape != (*ids.shape, 512):
                    raise ValueError('Unexpected NVIDIA logits layout; require batch × length × 512')
                raw_dtypes.add(str(logits.dtype))
                # Match the existing BF16 scoring convention, including FP32 CPU mean.
                values = token_logprobs(logits[:, :-1].to(torch.bfloat16), ids[:, 1:], torch, precision)
                scores.update(zip(selected, map(float, values.mean(axis=1)), strict=True))
                del ids, positions, logits, values
        return scores, {'raw_logit_dtypes': sorted(raw_dtypes), 'log_softmax_precision': precision,
                        'sequence_count': len(scores), 'prefix_reuse': False,
                        'scoring_path': getattr(self, 'scoring_path', 'direct'),
                        'reduction': 'NVIDIA predict_step GPU mean' if official else 'matched FP32 CPU mean'}

    def close(self):
        close_distributed(self.torch)


if __name__ == '__main__':
    import json
    import sys
    config = json.loads((ROOT / (sys.argv[1] if len(sys.argv) > 1 else 'config/benchmark.json')).read_text())
    print(json.dumps(runtime_check(config['model']), indent=2))
