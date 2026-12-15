"""Reconstruct the FASTA inputs for an EvoCache benchmark."""
import argparse
import csv
import hashlib
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'data'


def rows(table, panel=None):
    with (DATA / f'{table}.tsv').open(newline='') as handle:
        for row in csv.DictReader(handle, delimiter='\t'):
            if panel is None or row['panel'] == panel:
                yield row


def catalog():
    return {r['panel']: r for r in rows('panels')}


def segments(info):
    with (DATA / 'reference.fa').open() as handle:
        for header in handle:
            assembly, chrom, start = header.strip()[1:].split(':')
            bases = next(handle).strip()
            if (assembly, chrom) == (info['assembly'], info['chrom']):
                yield int(start), bases


def load_panel(name):
    """Check both alleles and the hash of the original ordered FASTA."""
    info = catalog()[name]
    length = int(info['length'])
    regions = list(segments(info))
    sequences, order, pairs = {}, {}, []
    for row in rows('windows', name):
        start = int(row['start'])
        ref = row['reference_id']
        for pos, bases in regions:
            if pos <= start and start + length <= pos + len(bases):
                sequences[ref] = bases[start - pos:start - pos + length]
                order[ref] = int(row['order'])
                break
        else:
            raise ValueError(f'Missing reference sequence for {ref}')
    for row in rows('variants', name):
        ref, alt = row['reference_id'], row['variant_id']
        i, bases = int(row['offset']), sequences[ref]
        if not 0 <= i < length or bases[i] != row['ref'] or row['ref'] == row['alt']:
            raise ValueError(f'Inconsistent substitution for {alt}')
        sequences[alt] = bases[:i] + row['alt'] + bases[i + 1:]
        order[alt] = int(row['order'])
        pairs.append(dict(reference_id=ref, variant_id=alt, variant_offset_0based=str(i),
                          ref=row['ref'], alt=row['alt'], length=str(length)))
    if (len(pairs) != int(info['variants']) or len(sequences) - len(pairs) != int(info['references'])
            or sorted(order.values()) != list(range(len(order)))):
        raise ValueError(f'Incorrect sequence count or order in {name}')
    ordered = {key: sequences[key] for key in sorted(order, key=order.get)}
    digest = hashlib.sha256()
    for key, sequence in ordered.items():
        digest.update(f'>{key}\n{sequence}\n'.encode())
    if digest.hexdigest() != info['sequence_sha256']:
        raise ValueError(f'Input hash mismatch for {name}')
    return ordered, pairs, {'fingerprint': digest.hexdigest()}


def export(name, out):
    sequences, pairs, _ = load_panel(name)
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'sequences.fasta').open('w', newline='\n') as handle:
        for key, bases in sequences.items():
            handle.write(f'>{key}\n{bases}\n')
    with (out / 'variants.tsv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pairs[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', nargs='?')
    parser.add_argument('--out', type=Path, help='new directory for sequences.fasta and variants.tsv')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--verify', action='store_true', help='check every panel against its original input')
    args = parser.parse_args()
    panels = catalog()
    if args.list:
        print(f'{"Panel":30} {"Length":>8} {"Refs":>6} {"Variants":>9}')
        for name, info in panels.items():
            print(f"{name:30} {info['length']:>8} {info['references']:>6} {info['variants']:>9}")
    elif args.verify:
        for name in panels:
            load_panel(name)
        print(f'Verified all {len(panels)} panels.')
    elif args.panel in panels and args.out:
        export(args.panel, args.out)
    else:
        parser.error('use --list, --verify or PANEL --out DIRECTORY')


if __name__ == '__main__':
    main()
