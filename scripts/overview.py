"""Compare scoring time with and without prefix reuse on each backend."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def cross_gene_figure(source, output):
    """Compare median scoring times on a shared percentage scale, without GPU dependencies."""
    from html import escape

    routes = [('vortex', 'fixed', 'Vortex', 'Grid', '#006d73'),
              ('flash_native_pool40_bulk', 'flash_prefix_cached', 'Evo2-Flash', 'EvoCache-Flash', '#5745a1')]
    data = defaultdict(dict)
    counts = {}
    with source.open() as f:
        for row in csv.DictReader(f):
            gene = row['gene']
            size = int(row['variants']), int(row['references'])
            key = row['method'], int(row['replicate'])
            if counts.setdefault(gene, size) != size or key in data[gene]:
                raise ValueError(f'Inconsistent cohort or duplicate trial for {gene}')
            data[gene][key] = float(row['scoring_seconds'])

    def comparison(gene, stock, cached):
        def time(method):
            return median(data[gene][method, rep] for rep in (1, 2, 3))
        baseline, result = time(stock), time(cached)
        return baseline, result, 100 * (1 - result / baseline)

    genes = sorted(data, key=lambda g: -comparison(g, 'vortex', 'fixed')[2])
    height = 120 + 70 * len(genes)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" '
        f'viewBox="0 0 1000 {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Reduction in scoring time with prefix caching</title>',
        '<desc id="desc">Each gene shows the number of variants and reference windows, '
        'then median seconds before and after caching on each backend. Longer bars indicate '
        'greater reductions in median time. Each full bar represents the original scoring time.</desc>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#182c3d">',
    ]

    def text(x, y, label, size=18, fill='#182c3d', weight=400, anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(label)}</text>')

    def rect(x, y, width, h, fill):
        svg.append(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="{h}" fill="{fill}"/>')

    muted = '#485e6e'
    text(24, 37, 'Reduction in scoring time with prefix caching', 25, weight=700)
    text(24, 68, 'Times are medians of three runs on an H100. The coloured bars show the percentage of time saved.', 17, muted)
    rect(24, 86, 952, 1, '#b7c6cc')
    text(24, 114, 'Gene', 19, weight=700)
    for j, (_, _, stock, cached, colour) in enumerate(routes):
        text(283 + 367*j, 114, f'{stock} → {cached}', 19, colour, 700)
    for i, gene in enumerate(genes):
        y = 147 + 70*i
        variants, refs = counts[gene]
        text(24, y, gene, 19, weight=700)
        text(24, y+23, f'{variants:,} variants · {refs:,} references', 14.5, muted)
        for j, (stock, cached, _, _, colour) in enumerate(routes):
            x = 283 + 367*j
            before, after, saved = comparison(gene, stock, cached)
            if not 0 <= saved <= 100:
                raise ValueError(f'{gene} has no valid time reduction for {cached}')
            text(x, y, f'{before:,.1f} → {after:,.1f} s')
            text(x+326, y, f'{saved:.1f}%', 18, colour, 700, 'end')
            rect(x, y+11, 326, 12, '#e8eef1')
            rect(x, y+11, 326 * saved / 100, 12, colour)
    svg.extend(['</g>', '</svg>'])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('\n'.join(svg) + '\n', encoding='utf-8')


if __name__ == '__main__':
    cross_gene_figure(ROOT / 'measurements/cross-gene.csv', ROOT / 'runs/figures/within-backend.svg')
