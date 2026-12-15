"""Recalculate the main comparisons from the recorded measurements, using only Python."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import correlation, median

DATA = Path(__file__).resolve().parents[1]
STOCK = ('vortex', 'nvidia', 'flash_native_pool40_bulk')
CACHED = ('fixed', 'flash_prefix_cached')
METHODS = ('vortex', 'fixed', 'flash_native_pool40_bulk', 'flash_prefix_cached')


def read(filename):
    with (DATA / filename).open(newline='') as handle:
        yield from csv.DictReader(handle, delimiter='\t' if filename.endswith('.tsv') else ',')


def speedups():
    trials = defaultdict(lambda: defaultdict(dict))
    for row in read('measurements/cross-gene.csv'):
        run = trials[row['gene']][int(row['replicate'])]
        method = row['method']
        if method in run:
            raise ValueError(f'Duplicate time for {method}')
        run[method] = float(row['scoring_seconds'])
    for gene, runs in sorted(trials.items()):
        if set(runs) != {1, 2, 3}:
            raise ValueError(f'Expected three runs for {gene}')
        ratios = defaultdict(list)
        for times in runs.values():
            fastest = min(times[m] for m in STOCK)
            for m in CACHED:
                ratios[m].append(fastest / times[m])
            ratios['grid_vs_vortex'].append(times['vortex'] / times['fixed'])
            ratios['cached_vs_stock_flash'].append(times[STOCK[-1]] / times[CACHED[-1]])
        yield gene, ratios


def ranks(values):
    """Assign the mean rank to tied measurements."""
    result = [0.] * len(values)
    order = sorted(range(len(values)), key=values.__getitem__)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[start]] == values[order[end]]:
            end += 1
        for index in order[start:end]:
            result[index] = (start + 1 + end) / 2
        start = end
    return result


def auroc(labels, scores):
    n = sum(labels)
    if not 0 < n < len(labels):
        raise ValueError('Both classes are required')
    total = sum(rank for label, rank in zip(labels, ranks(scores), strict=True) if label)
    return (total - n * (n + 1) / 2) / (n * (len(labels) - n))


def accuracy():
    targets = {(r['gene'], r['variant_id']): r for r in read('data/targets.tsv')}
    groups = defaultdict(list)
    for row in read('measurements/effects.csv'):
        target = targets.pop((row['gene'], row['variant_id']))
        if target['loss_of_function'] or target['assay_rank']:
            groups[row['gene']].append((target, row))
    if targets:
        raise ValueError('Missing model scores')
    for gene, pairs in sorted(groups.items()):
        binary = pairs[0][0]['loss_of_function'] != ''
        metric = 'AUROC' if binary else 'Spearman'
        key = 'loss_of_function' if binary else 'assay_rank'
        y = [float(target[key]) for target, _ in pairs]
        results = {}
        for method in METHODS:
            delta = [float(scores[method]) for _, scores in pairs]
            results[method] = (auroc(y, [-v for v in delta]) if binary
                               else correlation(ranks(y), ranks(delta)))
        yield gene.upper(), metric, len(y), results


def main():
    print('Median paired speedup over the fastest stock scorer in each run')
    print('Gene         Grid   EvoCache-Flash')
    for gene, values in speedups():
        grid, flash = (median(values[m]) for m in CACHED)
        print(f'{gene:<9} {grid:>6.2f}x {flash:>14.2f}x')
    print('\nAgreement with the functional assays, first matched run')
    print('Gene      Metric        n     Vortex       Grid      Flash   EvoCache-Flash')
    for gene, metric, n, results in accuracy():
        values = [results[m] for m in METHODS]
        print(f'{gene:<9} {metric:<9} {n:>5}' + ''.join(f'{v:>11.4f}' for v in values))


if __name__ == '__main__':
    main()
