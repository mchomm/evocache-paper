"""Group variants that can be scored from the same state."""

def groups_for(sequences, pairs):
    groups = {}
    for pair in pairs:
        ref = pair['reference_id']
        offset = int(pair['variant_offset_0based'])
        group = groups.setdefault(ref, {'reference_id': ref, 'offset': offset, 'names': [ref]})
        if group['offset'] != offset:
            raise ValueError('First experiment supports one mutation position per reference window')
        if offset < 1 or sequences[ref][:offset] != sequences[pair['variant_id']][:offset]:
            raise ValueError('Checkpoint requires a nonempty, exactly identical prefix')
        group['names'].append(pair['variant_id'])
    return list(groups.values())


def checkpoint_groups(sequences, pairs, spacing, first_checkpoint=0):
    """Pack independent SNVs behind a common earlier checkpoint, per reference.

    All rows in a bin have the same prefix length; their mutation positions may
    differ. A continuation includes any reference gap before the mutation. An
    optional first checkpoint anchors coarse spacing without changing DNA inputs.
    """
    if spacing < 1 or first_checkpoint < 0:
        raise ValueError('checkpoint spacing must be positive')
    groups = {}
    for pair in pairs:
        ref, name = pair['reference_id'], pair['variant_id']
        offset = int(pair['variant_offset_0based'])
        checkpoint = max(first_checkpoint,(offset // spacing) * spacing)
        if checkpoint < 1:
            raise ValueError('Mutation precedes the first checkpoint; reduce spacing or increase the window flank')
        if checkpoint > offset:
            raise ValueError('First checkpoint crosses a mutation')
        if sequences[ref][:checkpoint] != sequences[name][:checkpoint]:
            raise ValueError('Checkpoint crosses a mutation')
        group = groups.setdefault((ref, checkpoint),
            {'reference_id': ref, 'offset': checkpoint, 'names': [], 'mutation_offsets': []})
        group['names'].append(name)
        group['mutation_offsets'].append(offset)
    return [groups[key] for key in sorted(groups)]
