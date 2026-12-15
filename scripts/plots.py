"""Draw the main benchmark comparisons from the CSVs under measurements/."""
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from results import CACHED, DATA, read, speedups

OUT = DATA / 'runs' / 'figures'
GRID, FLASH = '#006d73', '#5745a1'
ORANGE, BLUE, GREY = '#ad4c15', '#2868a6', '#556371'
SCORERS = [('vortex', 'Vortex', GREY), ('fixed', 'Grid', GRID),
           ('flash_prefix_cached', 'EvoCache-Flash', FLASH)]


def save(fig, name):
    for ax in fig.axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e7ecef')
    fig.savefig(OUT / f'{name}.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def paired():
    runs = dict(speedups())
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout='constrained', sharey=True)
    for ax, method, title, colour in zip(axes, CACHED, ['Grid', 'EvoCache-Flash'], [GRID, FLASH]):
        for i, (gene, ratios) in enumerate(runs.items()):
            v = ratios[method]
            ax.hlines(i, min(v), max(v), color=colour, linewidth=2)
            ax.plot(median(v), i, 'o', color=colour, ms=5)
        ax.set_yticks(range(len(runs)), runs.keys())
        ax.axvline(1, color=GREY, lw=1, ls='--')
        ax.set(xlim=(0.95, 2.4), title=title, xlabel='Speedup over fastest stock scorer (×)')
    axes[0].invert_yaxis()
    save(fig, 'speedup')


def resources():
    series = defaultdict(list)
    for row in read('measurements/cross-gene.csv'):
        series[row['method'], row['gene']].append(float(row['peak_allocated_gib']))
    methods = [('vortex', 'Vortex'), ('fixed', 'Grid'), ('adaptive', 'Prefix Tree'),
               ('scheduled', 'Calibrated'), ('nvidia', 'BioNeMo'),
               ('flash_native_pool40_bulk', 'Stock Flash'), ('flash_prefix_cached', 'EvoCache-Flash')]
    genes = sorted({g for _, g in series})
    fig, ax = plt.subplots(figsize=(8.5, 3.2), layout='constrained')
    for i, (method, label) in enumerate(methods):
        for j, g in enumerate(genes):
            ax.scatter(i + (j - 4) / 19, median(series[method, g]), s=18,
                       color=FLASH if method.startswith('flash') else GRID)
    ax.set_xticks(range(len(methods)), [label for _, label in methods], rotation=16, ha='right')
    ax.set_ylim(bottom=0)
    ax.set_ylabel('Peak allocated memory (GiB)')
    save(fig, 'memory')
    rows = list(read('measurements/tokens.csv'))
    fig, ax = plt.subplots(figsize=(8, 3.2), layout='constrained')
    for column, offset, label, colour in [
            ('grid_avoided', -0.2, 'Grid, inputs avoided', GRID),
            ('flash_cache_hits', 0.2, 'EvoCache-Flash, tokens served from cache', FLASH)]:
        values = [int(r[column]) / int(r['total_inputs']) for r in rows]
        ax.bar([i + offset for i in range(len(rows))], values, 0.38, label=label, color=colour)
    ax.set_xticks(range(len(rows)), [r['gene'] for r in rows])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(ncols=2, loc='lower center', bbox_to_anchor=(.5, 1), frameon=False)
    save(fig, 'tokens')


def workload():
    methods = [('fixed', 'Grid', GRID), ('adaptive', 'Prefix Tree', ORANGE),
               ('scheduled', 'Calibrated', FLASH), ('nvidia', 'BioNeMo', BLUE)]
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.6), layout='constrained')
    for i, (name, key, label) in enumerate([('position', 'min_offset', 'Mutation offset (bases)'),
                                           ('reuse', 'variants_per_reference', 'Variants per reference')]):
        groups = defaultdict(list)
        for row in read(f'measurements/{name}.csv'):
            groups[row['gene'], row['method'], int(row[key])].append(float(row['speedup_vs_vortex']))
        ticks = sorted({k[2] for k in groups})
        for j, gene in enumerate(['BRCA1', 'BRCA2']):
            ax = axes[i, j]
            ax.axhline(1, color=GREY, lw=1, ls='--')
            for m, legend, colour in methods:
                y = [median(groups[gene, m, k]) for k in ticks]
                ax.plot(range(len(ticks)), y, '.-', color=colour, label=legend)
            ax.set_xticks(range(len(ticks)), ticks, fontsize=8)
            ax.set_xlabel(label)
            if not i:
                ax.set_title(gene)
            if not j:
                ax.set_ylabel('Speedup over Vortex (×)')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside lower center', ncols=4, frameon=False)
    save(fig, 'position-and-reuse')


def context():
    scores = {(r['condition'], r['method']): float(r['auroc']) for r in read('measurements/brca1-context.csv')}
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True, layout='constrained')
    for ax, placement, title in zip(axes, ['centered', 'prefix'], ['Centred', 'Extended before the variant']):
        keys = ['8k-centered', f'64k-{placement}', f'128k-{placement}']
        for method, name, colour in SCORERS:
            values = [scores.get((k, method), float('nan')) for k in keys]
            ax.plot(['8K', '64K', '128K'], values, 'o-', color=colour, ms=4, label=name)
        ax.set_title(title)
        ax.set_xlabel('Window length')
    axes[0].set_ylabel('BRCA1 loss-of-function AUROC')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=3, frameon=False)
    save(fig, 'brca1-context')


def pool():
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3), layout='constrained')
    for ax, field, label in zip(axes, ['scoring_seconds', 'peak_allocated_gib'],
                                ['Scoring time (s)', 'Peak allocated memory (GiB)']):
        data = defaultdict(list)
        for row in read('measurements/flash-pool.csv'):
            data[int(row['target_percent'])].append(float(row[field]))
        for target, colour in zip((40, 60, 85), (GRID, BLUE, FLASH)):
            value = median(data[target])
            bars = ax.bar(f'{target}%', value, color=colour, width=.6)
            ax.bar_label(bars, fmt='%.2f', padding=3)
        ax.margins(y=.16)
        ax.set_ylabel(label)
        ax.set_xlabel('Stock Flash memory target')
    save(fig, 'flash-pool')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    for plot in (paired, resources, workload, context, pool):
        plot()
    print(f'Wrote six figures to {OUT}')
