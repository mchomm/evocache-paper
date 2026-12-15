"""File formats and comparison helpers shared by EvoCache benchmarks."""
import csv
import hashlib
import json
import math
from pathlib import Path

SCORING = {'reduce_method': 'mean', 'prepend_bos': False,
           'average_reverse_complement': False, 'strand': 'forward_genomic',
           'first_base_scored': False}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False, default=str) + '\n')
    temporary.replace(path)


def load_workload(directory):
    directory = Path(directory)
    schema_path = directory / 'workload.schema.json'
    schema = json.loads(schema_path.read_text()) if schema_path.exists() else {'version': 1}
    if schema.get('version') not in (1, 2):
        raise ValueError('Unknown workload schema version')
    sequences, name, pieces = {}, None, []
    with (directory / 'sequences.fasta').open() as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith('>'):
                if name is not None:
                    if name in sequences:
                        raise ValueError(f'Duplicate FASTA ID: {name}')
                    sequences[name] = ''.join(pieces).upper()
                name, pieces = line[1:].split()[0], []
            else:
                if name is None:
                    raise ValueError('FASTA sequence before first header')
                pieces.append(line)
        if name is not None:
            if name in sequences:
                raise ValueError(f'Duplicate FASTA ID: {name}')
            sequences[name] = ''.join(pieces).upper()
    with (directory / 'variants.tsv').open(newline='') as handle:
        pairs = list(csv.DictReader(handle, delimiter='\t'))
    if not pairs or not sequences:
        raise ValueError('Empty workload')
    if len({p['variant_id'] for p in pairs}) != len(pairs):
        raise ValueError('Duplicate variant ID in mapping')
    referenced = set()
    for pair in pairs:
        reference, alternative = sequences[pair['reference_id']], sequences[pair['variant_id']]
        if schema['version'] == 2:
            if pair['reference_id'] == pair['variant_id'] or len(reference) != len(alternative):
                raise ValueError('Paired-sequence v2 requires distinct IDs and equal sequence lengths')
            changes = [i for i, (a, b) in enumerate(zip(reference, alternative)) if a != b]
            first = changes[0] if changes else len(reference)
            derived = {'variant_offset_0based': str(first), 'length': str(len(reference)),
                       'ref': reference[first] if changes else '', 'alt': alternative[first] if changes else '',
                       'mutation_count': str(len(changes)),
                       'variant_kind': 'snv' if len(changes) == 1 else ('substitutions' if changes else 'identical')}
            for key, value in derived.items():
                if key in pair and pair[key] != '' and str(pair[key]) != value:
                    raise ValueError(f'Paired-sequence {key} disagrees with FASTA: {pair["variant_id"]}')
                pair[key] = value
            pair.setdefault('functional_class', 'UNLABELED')
            referenced.update([pair['reference_id'], pair['variant_id']])
            continue
        offset, length = int(pair['variant_offset_0based']), int(pair['length'])
        if len(reference) != length or len(alternative) != length or not 0 <= offset < length:
            raise ValueError('Variant length/offset mismatch')
        if len(pair['ref']) != 1 or len(pair['alt']) != 1 or pair['ref'] == pair['alt']:
            raise ValueError('Expected a nontrivial SNV')
        if reference[offset] != pair['ref'] or alternative[offset] != pair['alt']:
            raise ValueError('Allele mismatch in FASTA/mapping')
        if reference[:offset] != alternative[:offset] or reference[offset + 1:] != alternative[offset + 1:]:
            raise ValueError('Mapped pair differs outside the SNV')
        referenced.update([pair['reference_id'], pair['variant_id']])
    if referenced != set(sequences):
        raise ValueError('FASTA contains unreferenced inputs')
    if schema['version'] == 2 and {p['reference_id'] for p in pairs} & {p['variant_id'] for p in pairs}:
        raise ValueError('Paired-sequence v2 requires separate reference and mutant IDs')
    if len({len(s) for s in sequences.values()}) != 1:
        raise ValueError('This initial benchmark requires equal-length inputs')
    if any(set(s) - set('ACGTN') or len(s) < 2 for s in sequences.values()):
        raise ValueError('Invalid DNA sequence')
    description = {'sequences': [{'id': name, 'length': len(sequence),
                    'sha256': hashlib.sha256(sequence.encode()).hexdigest()}
                   for name, sequence in sequences.items()], 'variants': pairs}
    if schema['version'] == 2:
        description['input_schema_version'] = 2
    fingerprint = hashlib.sha256(json.dumps(description, sort_keys=True).encode()).hexdigest()
    return sequences, pairs, {**description, 'fingerprint': fingerprint,
            'variant_count': len(pairs), 'unique_sequence_count': len(sequences),
            'logical_input_bases': sum(map(len, sequences.values())),
            'scored_token_positions': sum(len(s) - 1 for s in sequences.values())}


def variant_scores(pairs, scores):
    rows = []
    for pair in pairs:
        reference, alternative = float(scores[pair['reference_id']]), float(scores[pair['variant_id']])
        if not math.isfinite(reference) or not math.isfinite(alternative):
            raise ValueError('Non-finite model score')
        rows.append({**pair, 'reference_score': reference, 'alternative_score': alternative,
                     'delta_score': alternative - reference})
    return rows
