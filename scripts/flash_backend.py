#!/usr/bin/env python3
"""Pinned evo2_flash conversion and complete-sequence likelihood scoring.

No model/CUDA initialization on import. Existing Vortex weights are converted
locally; no substitute Hugging Face checkpoint is downloaded. The upstream
source is unchanged. BF16 comparison mode uses a copied source configuration.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
import time

from benchmark_utils import SCORING, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
FLASH_METHODS = {'bf16': ('flash_bf16_b4', 'flash_bf16_bulk'), 'native': ('flash_native_bulk',)}


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check_source(runtime, root=ROOT):
    source = root/runtime['source']['directory']
    lock = json.loads((root/runtime['source']['lock']).read_text())
    if lock['commit'] != runtime['source']['commit']:
        raise ValueError('Flash source commit differs from the source lock')
    for name, sha in lock['files'].items():
        if not (source/name).is_file() or file_hash(source/name) != sha:
            raise ValueError('Pinned Flash source changed: '+name)
    return source, lock


def runtime_check(runtime, root=ROOT):
    source, lock = check_source(runtime, root)
    import sys
    sys.path.insert(0, str(source))
    import torch
    import vllm
    import evo2_flash
    from vllm import SamplingParams
    from evo2_flash import api, convert
    versions = {'python': platform.python_version(), 'torch': str(torch.__version__),
                'cuda': torch.version.cuda, 'vllm': str(vllm.__version__),
                'torchcodec': importlib.metadata.version('torchcodec')}
    expected = runtime['versions']
    if (versions['vllm'].split('+')[0] != expected['vllm']
            or not versions['torch'].startswith(expected['torch_major_minor']+'.')
            or not versions['python'].startswith(expected['python_major_minor']+'.')
            or versions['cuda'] != expected['cuda'] or versions['torchcodec'] != expected['torchcodec']):
        raise ValueError('Flash runtime versions differ from the locked environment: '+str(versions))
    if Path(evo2_flash.__file__).resolve().parent != (source/'evo2_flash').resolve():
        raise ValueError('Imported a different Flash installation')
    params = SamplingParams(max_tokens=1, temperature=0., prompt_logprobs=0,
                            flat_logprobs=True, detokenize=False)
    if params.skip_reading_prefix_cache is not True:
        raise ValueError('vLLM prompt-logprob cache policy differs from the audited scoring path')
    return {'versions': versions, 'source_commit': lock['commit'], 'source_files': len(lock['files']),
        'scoring_skips_prefix_cache_read': True, 'scoring': SCORING,
        'imported_api_sha256': file_hash(api.__file__), 'imported_converter_sha256': file_hash(convert.__file__),
        'gpu_inference_performed': False}


def conversion_config(source, mode):
    if mode not in FLASH_METHODS:
        raise ValueError('Unknown Flash projection mode')
    effective = dict(source)
    if mode == 'bf16':
        effective['use_fp8_input_projections'] = False
    if mode == 'native' and not source.get('use_fp8_input_projections'):
        raise ValueError('The native FP8-labelled path requires FP8 in the original source config')
    return effective


def validate_converted(config, source, mode):
    expected = conversion_config(source, mode)
    for target, origin in [('hidden_size','hidden_size'), ('num_hidden_layers','num_layers'),
                           ('num_attention_heads','num_attention_heads'), ('intermediate_size','inner_mlp_size'),
                           ('vocab_size','vocab_size')]:
        if config[target] != expected[origin]:
            raise ValueError('Converted Flash geometry differs: '+target)
    if config['use_fp8_input_projections'] != expected['use_fp8_input_projections']:
        raise ValueError('Converted projection precision differs from requested mode')
    if config.get('rope_scaling') != ({'rope_type':'linear','factor':float(source['rotary_emb_scaling_factor'])}
            if source.get('use_interpolated_rotary_pos_emb') else None):
        raise ValueError('Converted rotary scaling differs from the source')
    if not config.get('conv_kernels_pre_flipped'):
        raise ValueError('Expected upstream FIR kernel-convention conversion')


def prepare_checkpoint(runtime, model, mode, root=ROOT):
    """One-time content-addressed conversion; safe reuse requires all hashes."""
    import yaml
    from evo2_flash.convert import convert_checkpoint
    _, lock = check_source(runtime, root)
    checkpoint = root/model['checkpoint']
    if file_hash(checkpoint) != model['sha256']:
        raise ValueError('Flash source checkpoint differs from the host/NVIDIA weights')
    source_path = root/model['source_config']
    source = yaml.safe_load(source_path.read_text())
    effective = conversion_config(source, mode)
    recipe = {'format':'evocache-flash-conversion-v1', 'checkpoint_sha256':model['sha256'],
        'source_config_sha256':file_hash(source_path), 'effective_config':effective, 'mode':mode,
        'upstream_commit':lock['commit'], 'upstream_files':lock['files'], 'runtime_versions':runtime['versions']}
    cache = root/runtime['conversion_cache']
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache/signature(recipe)
    started = time.perf_counter()
    reused = destination.exists()
    if not reused:
        stage = Path(tempfile.mkdtemp(prefix='conversion-',dir=cache))
        try:
            config_dir = stage/'source-config'; config_dir.mkdir()
            copied = config_dir/source_path.name
            copied.write_text(yaml.safe_dump(effective, sort_keys=False))
            converted = convert_checkpoint(str(checkpoint), str(copied), str(stage/'model'))
            validate_converted(converted, source, mode)
            files = {str(p.relative_to(stage)):file_hash(p) for p in stage.rglob('*') if p.is_file()}
            write_json(stage/'conversion.json', {'recipe':recipe, 'files':files, 'converted_config':converted,
                'conversion_seconds':time.perf_counter()-started, 'created_utc':datetime.now(timezone.utc).isoformat(),
                'precision_note':'BF16 mode disables source FP8 projections in a copied YAML; native mode retains selective upstream FP8. Upstream QKV/FIR/rotary transformations remain unchanged.'})
            stage.rename(destination)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    record = json.loads((destination/'conversion.json').read_text())
    if record['recipe'] != recipe:
        raise ValueError('Converted checkpoint provenance changed')
    for name, sha in record['files'].items():
        if file_hash(destination/name) != sha:
            raise ValueError('Converted checkpoint changed: '+name)
    validate_converted(record['converted_config'], source, mode)
    return destination/'model', {'reused':reused,'setup_seconds':time.perf_counter()-started,
        'original_conversion_seconds':record['conversion_seconds'],'directory':str(destination),
        'recipe_id':signature(recipe), 'recipe':recipe, 'converted_config':record['converted_config'],
        'files':record['files']}


def score_inputs(engine, sequences, admission_limit, deadline=None):
    """An explicit outer limit controls admission; upstream batch_size does not."""
    from cache_scorer import check_deadline
    names, scores, calls = list(sequences), {}, 0
    size = len(names) if admission_limit is None else admission_limit
    if type(size) is not int or size < 1:
        raise ValueError('Admission limit must be a positive integer')
    for start in range(0, len(names), size):
        check_deadline(deadline)
        selected = names[start:start+size]
        values = engine.score_sequences([sequences[n] for n in selected], batch_size=1,
            prepend_bos=False, reduce_method='mean', average_reverse_complement=False)
        if len(values) != len(selected):
            raise ValueError('Flash returned the wrong number of sequence scores')
        scores.update(zip(selected, map(float,values), strict=True))
        calls += 1
    return scores, {'outer_admission_limit':admission_limit,'engine_score_calls':calls,
        'likelihood_precision':'fp32', 'prefix_cache_read_for_scoring':False,
        'reference_deduplication':'each reference ID scored once in the complete trial'}


class FlashBackend:
    warmup_full_workload = True
    def __init__(self, design, out, deadline, torch, mode, phase=None):
        from evo2_flash import Evo2
        self.mode, self.torch, self.deadline = mode, torch, deadline
        phase_config = design.get('flash_phases', {}).get(phase, {})
        self.methods = phase_config.get('methods', FLASH_METHODS[mode])
        self.warmup_max_sequences = design['execution'].get('flash_warmup_max_sequences')
        self.profile = None
        self.runtime = runtime_check(design['flash_runtime'], ROOT)
        started = time.perf_counter()
        converted, self.conversion = prepare_checkpoint(design['flash_runtime'], design['model'], mode)
        write_json(out/'conversion.json', self.conversion)
        self.conversion_seconds = time.perf_counter()-started
        e = {**design['flash_engine'], **phase_config.get('engine_overrides', {})}
        total = torch.cuda.get_device_properties(0).total_memory
        fraction = e['gpu_memory_utilization']
        self.gpu_memory_utilization = fraction
        self.prefix_methods = phase_config.get('prefix_scoring', False)
        self.record_token_scores = phase_config.get('record_token_scores', False)
        self.reference_families_per_group = phase_config.get('reference_families_per_group')
        if not 0 < fraction < .95:
            raise ValueError('Flash memory envelope must fit the allocated GPU with headroom')
        started = time.perf_counter()
        scheduler_options = {key: e[key] for key in ('enable_chunked_prefill',) if key in e}
        self.engine = Evo2('evo2_7b', local_path=str(converted), max_model_len=design['length']+1,
            gpu_memory_utilization=fraction, max_num_seqs=e['max_num_seqs'],
            max_num_batched_tokens=e['max_num_batched_tokens'], kv_cache_dtype=e['kv_cache_dtype'],
            speculative=None, cfg=False, **scheduler_options)
        torch.cuda.synchronize()
        self.load_seconds = time.perf_counter()-started
        self.effective_engine_config = dict(self.engine.engine_config)
        self.effective_engine_config['declared_gpu_budget_bytes']=int(total*fraction)
        self.cached_tokens = []
        original = self.engine.llm.generate
        def observed(*args, **kwargs):
            outputs = original(*args, **kwargs)
            self.cached_tokens.extend(getattr(o,'num_cached_tokens',None) for o in outputs)
            return outputs
        self.engine.llm.generate = observed
        from evo2_flash.test.test_evo2 import read_prompts
        prompts = read_prompts()
        values, _ = score_inputs(self.engine, dict(enumerate(prompts)), 4, deadline)
        loss = -sum(values.values())/len(values)
        self.official_check = {'mean_loss':loss,'expected_mean_loss':.3476563,
                               'absolute_tolerance':.001,'passed':abs(loss-.3476563)<.001}
        write_json(out/'official-model-check.json', self.official_check)
        if not self.official_check['passed']:
            raise ValueError('Flash failed the upstream short-prompt model check; see saved conversion/configuration and check result')

    def execute(self, sequences, pairs, strategy, budget=None, margin=0):
        from benchmark_panel import gpu_measure
        if strategy['method'] not in self.methods or budget is not None:
            raise ValueError('Unsupported Flash strategy or memory-controller invocation')
        reset_started = time.perf_counter()
        reset = self.engine.llm.reset_prefix_cache()
        reset_seconds = time.perf_counter()-reset_started
        if reset is False:
            raise RuntimeError('Could not reset Flash prefix state before a trial')
        self.cached_tokens = []
        admission = strategy['batch_size'] if strategy['method'].endswith(('_b4', '_single')) else None
        prefix = self.prefix_methods is True or bool(self.prefix_methods and strategy['method'] in self.prefix_methods)
        if prefix:
            from flash_prefix_scoring import score_prefixes
            reuse = strategy['method'].endswith('_cached')
            result, diagnostic, metrics = gpu_measure(self.torch,
                lambda: score_prefixes(self.engine, sequences, pairs, reuse, self.deadline,
                                       record_token_scores=self.record_token_scores,
                                       reference_families_per_group=self.reference_families_per_group))
        else:
            reuse = False
            result, diagnostic, metrics = gpu_measure(self.torch,
                lambda: score_inputs(self.engine,sequences,admission,self.deadline))
        known = [n for n in self.cached_tokens if n is not None]
        if not reuse and any(n != 0 for n in known):
            raise ValueError('Flash unexpectedly reused prefix tokens in the audited full-scoring path')
        diagnostic.update(projection_mode=self.mode, cache_reset_seconds=reset_seconds,
            configured_gpu_memory_utilization=self.gpu_memory_utilization,
            cached_token_observation_count=len(known),
            observed_cached_tokens=diagnostic.get('observed_cached_tokens', sum(known)),
            cache_observation_complete=len(known)==len(sequences),
            cache_observation_overhead_included=True,
            configured_engine_max_num_seqs=self.effective_engine_config['max_num_seqs'],
            configured_engine_max_num_batched_tokens=self.effective_engine_config['max_num_batched_tokens'])
        return result, diagnostic, metrics

    def close(self):
        # Each precision mode has its own process. Process exit releases vLLM's
        # allocator/compiled graphs without private shutdown APIs.
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check'])
    parser.add_argument('--runtime', type=Path, default=ROOT/'config/flash/runtime.json')
    args = parser.parse_args()
    audit=runtime_check(json.loads(args.runtime.read_text()))
    destination=ROOT/'logs/setup/flash-runtime-check.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    write_json(destination,audit)
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()
