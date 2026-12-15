"""Measure a synchronized scoring pass with weights already on the GPU."""
import gc
import json
from pathlib import Path
import resource
import time

from benchmark_utils import file_hash, write_json
from cache_scorer import check_deadline

ROOT = Path(__file__).resolve().parents[1]


def gpu_measure(torch,execute):
    gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    before=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
    cpu=resource.getrusage(resource.RUSAGE_SELF)
    started=time.perf_counter()
    values,diagnostic=execute()
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-started
    after=resource.getrusage(resource.RUSAGE_SELF)
    return values,diagnostic,{'scoring_seconds':elapsed,
        'allocated_before_bytes':before,'allocated_after_bytes':torch.cuda.memory_allocated(),
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
        'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
        'cpu_user_seconds':after.ru_utime-cpu.ru_utime,'cpu_system_seconds':after.ru_stime-cpu.ru_stime,
        'process_peak_rss_bytes_so_far':after.ru_maxrss*1024}


def score_full_sequences(evo, scorer, sequences, batch_size, precision, deadline=None):
    """Keep the public Evo2 path for native scoring and change only likelihood precision."""
    if precision == 'native':
        with scorer.torch.inference_mode():
            values = evo.score_sequences(list(sequences.values()), batch_size=batch_size,
                reduce_method='mean', prepend_bos=False, average_reverse_complement=False)
        return dict(zip(sequences, map(float, values), strict=True)), {}
    if precision != 'fp32':
        raise ValueError(f'Unknown likelihood precision: {precision}')
    scores = {}
    names = list(sequences)
    with scorer.torch.inference_mode():
        for start in range(0, len(names), batch_size):
            check_deadline(deadline)
            batch_names = names[start:start + batch_size]
            ids, _ = scorer.prepare_batch([sequences[name] for name in batch_names], evo.tokenizer)
            logits, _ = evo.model(ids)
            # Follow Evo2's full-pass reduction order, promoting logits before log-softmax.
            logprobs = scorer.torch.log_softmax(logits.float(), dim=-1)[:, :-1]
            values = logprobs.gather(2, ids[:, 1:].unsqueeze(-1)).squeeze(-1).cpu().numpy()
            scores.update(zip(batch_names, map(float, values.mean(axis=1)), strict=True))
            del ids, logits, logprobs, values
    return scores, {'likelihood_precision': precision}


def official_check(evo, out):
    """Reuse loaded model and enforce the upstream check rather than just printing."""
    from evo2.test import test_evo2 as upstream
    from importlib import resources
    criteria = json.loads((ROOT / 'config/published-references.json').read_text())['official_7b_forward_test']
    prompts = Path(str(resources.files('evo2.test.data').joinpath('prompts.csv')))
    if file_hash(upstream.__file__) != criteria['test_file_sha256'] or file_hash(prompts) != criteria['prompts_file_sha256']:
        raise ValueError('Official test or prompts differ from recorded reference hashes')
    started = time.perf_counter()
    sequences = upstream.read_prompts(str(prompts))
    accuracies, losses = upstream.test_forward_pass(model=evo, sequences=sequences)
    mean_loss = sum(losses) / len(losses)
    result = {'prompt_count': len(sequences), 'losses': losses, 'accuracies': accuracies,
              'mean_loss': mean_loss, 'mean_accuracy_percent': 100 * sum(accuracies) / len(accuracies),
              'expected_mean_loss': criteria['expected_mean_cross_entropy_loss'],
              'loss_absolute_tolerance': criteria['official_loss_absolute_tolerance'],
              'passed': abs(mean_loss - criteria['expected_mean_cross_entropy_loss']) < criteria['official_loss_absolute_tolerance'],
              'seconds': time.perf_counter() - started, 'source': criteria['source']}
    write_json(out / 'official-model-check.json', result)
    if not result['passed']:
        raise ValueError('Official forward test loss failed; see official-model-check.json')


def bounded_warmup(sequences, pairs, maximum, batch_size):
    """Globally bounded first/last reference groups, stratified by allele count."""
    if maximum < batch_size+1:
        raise ValueError('Warmup limit must accommodate one reference and a full branch batch')
    families = {}
    for pair in pairs:
        families.setdefault(pair['reference_id'], []).append(pair)
    buckets = {}
    for ref, rows in sorted(families.items()):
        buckets.setdefault(len(rows), []).append(ref)
    chosen, names = [], set()
    for count, refs in sorted(buckets.items()):
        for ref in dict.fromkeys((refs[0], refs[-1])):
            rows = sorted(families[ref], key=lambda p:p['variant_id'])
            wanted = {p['variant_id'] for p in rows[:batch_size]+rows[-batch_size:]}
            pool = [p for p in rows if p['variant_id'] in wanted]
            room = maximum-len(names)-int(ref not in names)
            pool = pool[:max(0, room)]
            if pool:
                chosen.extend(pool); names.add(ref); names.update(p['variant_id'] for p in pool)
    if not chosen:
        raise ValueError('No complete reference/variant warmup pairs fit the limit')
    return {n:s for n,s in sequences.items() if n in names}, chosen
