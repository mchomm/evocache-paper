#!/usr/bin/env python3
"""Inspect Grid checkpoint reuse on CPU using prepared FASTA and variant mappings."""

import argparse
from collections import Counter
import csv
import math
from pathlib import Path

from ablation_backend import cap_fixed_plan
from benchmark_utils import load_workload, write_json
from panels import catalog, load_panel
from prefix_planner import DEFAULTS, checkpoint_bytes, fixed_plan, settings

MIB = 2**20
SCOPE = (
    'Token counts compare the model inputs required by each plan. Wall time also depends on '
    'batch occupancy, checkpoint capture and restore, and the independent scoring backend. '
    'For a close comparison, time a small sample of whole reference families under both methods.'
)
MEMORY = (
    'The budget covers one saved Evo 2 7B snapshot. Total GPU memory also includes '
    'model weights, the live reference scan, branch states and workspace.'
)


def inspect_grid(sequences, pairs, *, batch_size, spacing, options=None, capped=True):
    """Return the production Grid plan's token accounting and per-checkpoint counts."""
    options = settings(options)
    references = {pair['reference_id'] for pair in pairs}
    variants = {pair['variant_id'] for pair in pairs}
    if references & variants:
        raise ValueError('Assign distinct IDs to reference and alternate sequences')
    uncapped = fixed_plan(sequences, pairs, spacing, batch_size)
    plan = cap_fixed_plan(sequences, uncapped, options) if capped else uncapped
    depths = Counter()
    ref_scans = set()
    checkpoints = []
    ordinary = []
    for group in plan['groups']:
        prefix = group['prefix_length']
        if not prefix:
            ordinary.extend(group['members'])
            continue
        ref = group['anchor_id']
        count = len(group['members']) - 1
        ref_scans.add(ref)
        depths[prefix] += 1
        checkpoints.append({
            'reference_id': ref, 'prefix_tokens': prefix, 'variants': count,
            'restore_batches': math.ceil(count / batch_size),
            'estimated_snapshot_bytes': checkpoint_bytes(prefix, options),
            'model_input_tokens_saved': prefix * count,
        })
    independent = sum(map(len, sequences.values()))
    saved = sum(row['model_input_tokens_saved'] for row in checkpoints)
    uncapped_saved = sum(group['prefix_length'] * (len(group['members']) - 1)
                         for group in uncapped['groups'])
    ordinary_variants = len(variants.intersection(ordinary))
    return {
        'settings': {'checkpoint_spacing': spacing, 'branch_batch_size': batch_size,
                     'snapshot_budget_bytes': options['max_checkpoint_bytes'] if capped else None,
                     'snapshot_fixed_bytes': options['fixed_state_bytes'],
                     'snapshot_kv_bytes_per_token': options['kv_bytes_per_token']},
        'context_tokens': plan['length'], 'reference_count': len(references), 'variant_count': len(variants),
        'reference_scan_count': len(ref_scans),
        'reference_scan_tokens': sum(len(sequences[ref]) for ref in ref_scans),
        'ordinary_sequence_count': len(ordinary),
        'ordinary_variant_count': ordinary_variants,
        'ordinary_model_input_tokens': sum(len(sequences[name]) for name in ordinary),
        'reusing_variant_count': len(variants) - ordinary_variants,
        'checkpoint_count': len(checkpoints),
        'checkpoint_depth_counts': dict(sorted(depths.items())),
        'deepest_checkpoint_tokens': max(depths, default=0),
        'restore_count': sum(row['restore_batches'] for row in checkpoints),
        'max_estimated_snapshot_bytes': max((row['estimated_snapshot_bytes'] for row in checkpoints), default=0),
        'independent_model_input_tokens': independent,
        'grid_model_input_tokens': independent - saved,
        'model_input_tokens_saved': saved,
        'model_input_tokens_saved_percent': 100 * saved / independent,
        'uncapped_model_input_tokens_saved': uncapped_saved,
    }, checkpoints


def report_content(summary):
    counts = summary['checkpoint_count']
    branches = summary['reusing_variant_count']
    ordinary = summary['ordinary_variant_count']
    saved = summary['model_input_tokens_saved']
    clipped = summary['uncapped_model_input_tokens_saved'] - saved
    if counts:
        explanation = (
            f'Grid would reuse exact prefixes for {branches:,} of {summary["variant_count"]:,} variants '
            f'across {counts:,} checkpoints. It would evaluate {saved:,} fewer input tokens '
            f'({summary["model_input_tokens_saved_percent"]:.2f}%) than independent scoring.'
        )
    elif clipped:
        explanation = 'The snapshot budget leaves no eligible Grid checkpoint. All sequences use ordinary scoring.'
    else:
        explanation = 'The shared prefixes end before the first Grid boundary. All sequences use ordinary scoring.'
    paragraphs = [explanation]
    if ordinary and counts:
        paragraphs.append(f'{ordinary:,} variants would use ordinary scoring.')
    if clipped:
        paragraphs.append(f'The snapshot budget removes {clipped:,} tokens of potential reuse at this spacing.')
    cap = summary['settings']['snapshot_budget_bytes']
    rows = [
        ('Reference windows', f'{summary["reference_count"]:,}'),
        ('Variants', f'{summary["variant_count"]:,}'),
        ('Input length', f'{summary["context_tokens"]:,} tokens'),
        ('Grid spacing', f'{summary["settings"]["checkpoint_spacing"]:,} tokens'),
        ('Branch batch size', summary['settings']['branch_batch_size']),
        ('Snapshot budget', f'{cap/MIB:,.0f} MiB' if cap is not None else 'Uncapped'),
        ('Deepest checkpoint', f'{summary["deepest_checkpoint_tokens"]:,} tokens'),
        ('Largest estimated snapshot', f'{summary["max_estimated_snapshot_bytes"]/MIB:,.1f} MiB'),
        ('Checkpoint restore batches', f'{summary["restore_count"]:,}'),
        ('Input tokens with independent scoring', f'{summary["independent_model_input_tokens"]:,}'),
        ('Input tokens with Grid', f'{summary["grid_model_input_tokens"]:,}'),
    ]
    return paragraphs, rows


def save_report(out, summary, checkpoints):
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'preflight.json', summary)
    with (out / 'checkpoints.tsv').open('w', newline='') as handle:
        fields = ('reference_id', 'prefix_tokens', 'variants', 'restore_batches',
                  'estimated_snapshot_bytes', 'model_input_tokens_saved')
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        writer.writerows(checkpoints)
    paragraphs, rows = report_content(summary)
    title = 'EvoCache workload preflight'
    markdown = [f'# {title}', '', *[line for para in paragraphs for line in (para, '')],
                '| Metric | Estimate |', '| --- | --- |']
    markdown.extend(f'| {name} | {value} |' for name, value in rows)
    markdown.extend(['', MEMORY, '', SCOPE, '',
                     '[Checkpoint details](checkpoints.tsv) · [JSON summary](preflight.json)'])
    (out / 'report.md').write_text('\n'.join(markdown) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workload', type=Path, help='panel name or directory with sequences.fasta and variants.tsv')
    parser.add_argument('--checkpoint-spacing', type=int, default=1024)
    parser.add_argument('--batch-size', type=int, default=4)
    memory = parser.add_mutually_exclusive_group()
    memory.add_argument('--snapshot-mib', type=int, default=DEFAULTS['max_checkpoint_bytes'] // MIB,
                        help='GPU tensor budget for one snapshot in MiB (default: %(default)s)')
    memory.add_argument('--uncapped', action='store_true', help='use the uncapped Grid plan')
    parser.add_argument('--out', type=Path, help='new directory for Markdown, JSON and checkpoint TSV')
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error(f'Output directory already exists: {args.out}')
    try:
        sequences, pairs, workload = (load_panel(str(args.workload))
            if str(args.workload) in catalog() else load_workload(args.workload))
        summary, checkpoints = inspect_grid(
            sequences, pairs, batch_size=args.batch_size, spacing=args.checkpoint_spacing,
            options={'max_checkpoint_bytes': args.snapshot_mib * MIB}, capped=not args.uncapped)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.error(f'{args.workload}: {exc}')
    summary.update(schema_version=1, workload_fingerprint=workload['fingerprint'])
    paragraphs, rows = report_content(summary)
    print('\n\n'.join(paragraphs))
    for name, value in rows:
        print(f'{name:<38} {value}')
    print(f'\n{MEMORY}\n{SCOPE}')
    if args.out is not None:
        save_report(args.out, summary, checkpoints)
        print(f'\nReport written to {args.out / "report.md"}')


if __name__ == '__main__':
    main()
