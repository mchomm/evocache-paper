"""Score one panel with one resident model. Run each backend in a separate process."""
import argparse
import csv
import json
from pathlib import Path
import random
import sys
import time

from ablation_backend import HOST_METHODS, HostBackend, NvidiaBackend
from benchmark_panel import bounded_warmup
from benchmark_utils import variant_scores, write_json
from panels import catalog, load_panel

ROOT = Path(__file__).resolve().parents[1]
GIB = 2**30


def config(name):
    return json.loads((ROOT / 'config' / name).read_text())


def protocol(panel):
    """Start with the cross-gene settings and apply the changes for each experiment."""
    d = config('benchmark.json')
    d['length'] = int(catalog()[panel]['length'])
    d['flash_runtime'] = config('flash/runtime.json')
    e = d['execution']
    d['overrides'] = {}
    if '-offset-' in panel or '-seed-' in panel:
        e.update(methods=list(HOST_METHODS) + ['nvidia'], seed=854,
                 uncapped_grid=False, check_admission=False, max_checkpoint_bytes=GIB,
                 memory_margin_bytes=GIB, warmup_max_sequences=None)
        e.pop('prefix_planner')
        e.pop('prefix_schedule')
        if '-offset-' in panel:
            d['offsets'] = list(range(512, 8192, 1024))
        else:
            d['checkpoint_cap_tokens'] = 4096
    elif panel.startswith('brca1-') and 'k-' in panel:
        e.update(batch_size=1, uncapped_grid=False, check_admission=False,
                 warmup_max_sequences=2, flash_warmup_max_sequences=2)
        e['max_checkpoint_bytes'] = e['prefix_planner']['max_checkpoint_bytes'] = 16 * GIB
        d['ordered'] = True
        e['methods'] = ([] if d['length'] == 131072 else ['vortex']) + ['fixed', 'flash_prefix_cached']
        d['flash_phases'] = {'flash_context': dict(
            mode='native', methods=['flash_prefix_cached'], prefix_scoring=True,
            reference_families_per_group=1, engine_overrides=dict(
                gpu_memory_utilization=0.50, max_num_seqs=1, max_num_batched_tokens=16384,
                enable_chunked_prefill=True))}
    elif panel.endswith(('-prefix', '-suffix', '-original')):
        e.update(batch_size=1, uncapped_grid=False, check_admission=False, warmup_full_workload=True,
                 methods=['vortex', 'fixed', 'fixed_512mib', 'fixed_recompute', 'nvidia', 'flash_native_single'])
        e['max_checkpoint_bytes'] = e['prefix_planner']['max_checkpoint_bytes'] = 3 * GIB
        d['overrides']['fixed_512mib'] = dict(method='fixed', checkpoint_cap_tokens=6144)
        d['flash_engine']['gpu_memory_utilization'] = 0.40
        d['flash_phases'] = {'flash_native': dict(mode='native', methods=['flash_native_single'])}
    elif panel.endswith('-batch'):
        e.update(methods=['fixed', 'vortex', 'nvidia', 'flash_native_pool40_bulk'],
                 flash_warmup_max_sequences=32)
    elif panel == 'brca1-192':
        d['overrides'] = {
            'cache_aggregate': dict(method='fixed', iir_backend='aggregated_fft'),
            'split_aggregate': dict(method='fixed_recompute', iir_backend='aggregated_fft'),
            'cache_trajectory': dict(method='fixed', iir_backend='modal_fft'),
            'split_trajectory': dict(method='fixed_recompute', iir_backend='modal_fft'),
            'keep_views': dict(method='fixed', storage_mode='retained_views'),
            'keep_trajectory': dict(method='fixed', iir_backend='modal_fft', storage_mode='retained_views')}
        e['methods'] = ['vortex', 'fixed', 'fixed_recompute'] + list(d['overrides'])
        d['flash_phases'] = {}
        for percent in (40, 60, 85):
            phase = 'flash_native' if percent == 85 else f'flash_native_pool{percent}'
            method = phase + '_bulk'
            e['methods'].append(method)
            d['flash_phases'][phase] = dict(mode='native', methods=[method],
                                            engine_overrides=dict(gpu_memory_utilization=percent / 100))
    return d


def strategies(d, backend, methods=None):
    e = d['execution']
    accepted = {'host': HOST_METHODS, 'nvidia': NvidiaBackend.methods,
                **{k: v['methods'] for k, v in d['flash_phases'].items()}}
    choices = {}
    for name in e['methods']:
        row = dict(method=name, batch_size=e['batch_size'],
                   checkpoint_cap_tokens=d.get('checkpoint_cap_tokens'))
        row.update(d['overrides'].get(name, {}))
        if row['method'] in accepted.get(backend, ()):
            choices[name] = row
    if not choices:
        valid = [b for b, group in accepted.items() if set(e['methods']).intersection(group)]
        raise ValueError('Choose a backend for this panel from ' + ', '.join(valid))
    if methods and not set(methods).issubset(choices):
        raise ValueError('Available methods are ' + ', '.join(choices))
    return {name: row for name, row in choices.items() if not methods or name in methods}


def warmup(backend, e, sequences, pairs):
    batch = e['batch_size']
    if e['warmup_full_workload']:
        return sequences, pairs
    if backend == 'nvidia' and e['check_admission']:
        return dict(list(sequences.items())[:batch]), []
    if backend.startswith('flash'):
        names = set(list(sequences)[:e['flash_warmup_max_sequences']])
        subset = [p for p in pairs if p['variant_id'] in names]
        names.update(p['reference_id'] for p in subset)
    elif e['warmup_max_sequences']:
        return bounded_warmup(sequences, pairs, e['warmup_max_sequences'], batch)
    else:
        subset = pairs[:batch]
        names = {p[k] for p in subset for k in ('reference_id', 'variant_id')}
    return {k: v for k, v in sequences.items() if k in names}, subset


def start_backend(name, design, sequences, out):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Scoring needs a CUDA GPU. Use --dry-run to check the workload on CPU.')
    torch.manual_seed(design['execution']['seed'])
    torch.cuda.manual_seed_all(design['execution']['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    if name == 'host':
        sys.path.insert(0, str(ROOT / 'external/EvSpark'))
        return HostBackend(design, sequences, out, None, torch)
    if name == 'nvidia':
        return NvidiaBackend(design, sequences, out, None, torch)
    from flash_backend import FlashBackend
    sys.path.insert(0, str(ROOT / design['flash_runtime']['source']['directory']))
    phase = design['flash_phases'][name]
    return FlashBackend(design, out, None, torch, phase['mode'], phase=name)


def run(args, d, methods, sequences, pairs, warm):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'settings.json', dict(panel=args.panel, backend=args.backend,
               replicate=args.replicate, passes=args.passes, design=d, strategies=methods))
    backend = start_backend(args.backend, d, sequences, out)
    try:
        for i in range(args.passes):
            names = list(methods)
            if not d.get('ordered'):
                key = args.panel if '-' in args.panel else f'{args.panel}-r{args.replicate}'
                random.Random(d['execution']['seed'] + i + sum(map(ord, key))).shuffle(names)
            for name in names:
                strategy = methods[name]
                base = out / f'{name}-{i + 1}'
                if i == 0:
                    started = time.perf_counter()
                    backend.execute(*warm, strategy)
                    print(f'{name} warmup took {time.perf_counter() - started:.2f} s', flush=True)
                scores, diagnostics, metrics = backend.execute(sequences, pairs, strategy)
                if set(scores) != set(sequences):
                    raise ValueError(f'Unexpected sequence IDs for {name}')
                rows = variant_scores(pairs, scores)
                metrics['variants_per_second'] = len(pairs) / metrics['scoring_seconds']
                write_json(base.with_suffix('.json'), dict(metrics=metrics, diagnostics=diagnostics))
                with base.with_suffix('.csv').open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                print(f"{name} pass {i + 1}   {metrics['scoring_seconds']:.2f} s   "
                      f"{metrics['peak_allocated_bytes'] / GIB:.2f} GiB", flush=True)
    finally:
        backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', help='see scripts/panels.py --list')
    parser.add_argument('--backend', default='host', help='host, nvidia or a Flash configuration')
    parser.add_argument('--methods', nargs='+', help='subset of methods in this backend')
    parser.add_argument('--replicate', type=int, default=1, help='cross-gene run number, starting at 1')
    parser.add_argument('--batch-size', type=int, choices=(1, 2, 4, 8, 16))
    parser.add_argument('--passes', type=int, default=1, help='timed passes after warmup')
    parser.add_argument('--out', type=Path, help='new directory for per-variant scores and measurements')
    parser.add_argument('--dry-run', action='store_true', help='check the inputs and settings without a GPU')
    args = parser.parse_args()
    if args.panel not in catalog():
        parser.error('unknown panel, see scripts/panels.py --list')
    if args.replicate < 1 or args.passes < 1 or (not args.dry_run and not args.out):
        parser.error('use positive counts and supply a new --out directory for scoring')
    d = protocol(args.panel)
    e = d['execution']
    if args.batch_size:
        if e['batch_size'] == 1 or args.backend.startswith('flash'):
            parser.error('the batch sweep applies to the 8K Vortex and NVIDIA runs')
        e['batch_size'] = args.batch_size
    try:
        methods = strategies(d, args.backend, args.methods)
    except ValueError as exc:
        parser.error(str(exc))
    if args.panel == 'brca1-192' and args.backend.startswith('flash'):
        e['warmup_full_workload'] = True
    e['methods'] = list(methods)
    e['repeats'] = args.passes
    sequences, pairs, _ = load_panel(args.panel)
    warm = warmup(args.backend, e, sequences, pairs)
    print(f"{args.panel}   {len(pairs):,} variants   {len(sequences) - len(pairs):,} references   "
          f"{d['length']:,} bases   {len(warm[0])} warmup sequences")
    print(', '.join(methods))
    if not args.dry_run:
        run(args, d, methods, sequences, pairs, warm)


if __name__ == '__main__':
    main()
