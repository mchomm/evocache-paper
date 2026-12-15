# Measurements

## Nine-gene benchmark

[cross-gene.csv](cross-gene.csv) contains three runs per gene, with all
11 configurations on the same H100 within a run. Times are in seconds.
Peak allocated memory includes the model weights and any Flash memory pool.

| CSV name | Method |
| --- | --- |
| `vortex`, `vortex_fp32` | Vortex with native or FP32 likelihoods |
| `fixed`, `adaptive`, `scheduled` | Grid, Prefix Tree and Calibrated |
| `nvidia` | NVIDIA BioNeMo |
| `flash_native_pool40_bulk` | Stock Evo2-Flash with a 40% memory target |
| `flash_prefix_cached`, `flash_prefix_recompute` | EvoCache-Flash with cache reads enabled or disabled at 40% |
| `flash_native_bulk`, `flash_bf16_bulk` | Stock Evo2-Flash with native or BF16 projections at 85% |

Scoring times include planning. We report [median planning times](planning.csv)
and the [three individual runs](planning-runs.csv). [Token counts](tokens.csv)
include reference windows. For Grid we count tokens skipped and for
EvoCache-Flash we count tokens served from the cache.

## Variant effects

[effects.csv](effects.csv) gives the alternate score minus the reference
score for each variant. All three runs gave the same values. Join with
[targets.tsv](../data/targets.tsv) on `gene` and `variant_id`.

For the seven genes with binary labels, we used the negative of the variant
effect to rank loss of function (1) and omitted unlabelled variants from
AUROC calculations. For BRCA1, the negative class includes intermediate
variants. For BRCA2 and TP53 we calculated Spearman correlations with
the experimental measurements, averaging tied ranks. We kept the original direction of
the TP53 assay, where higher values indicate greater loss of function.

The `effect_spearman_vs_vortex` column in [cross-gene.csv](cross-gene.csv)
compares each method's variant ranking with Vortex's.

## Additional experiments

| Data | Measurements |
| --- | --- |
| [Mutation position](position.csv) | The same 24 variants per gene at eight offsets, two passes each. |
| [Variants per reference](reuse.csv) | Two sets of nested subsets, with checkpoint depth limited to 4,096 bases. Five passes per set for 1–8 variants and two for 16–128. |
| [BRCA1 context](brca1-context.csv) | One run per window placement and length. The 95% intervals for AUROC differences use 2,000 paired resamples of genomic sites. |
| [LDLR and SCN5A context](context-sweep.csv) | Two passes on 16 variants per gene with 512 MiB and 3 GiB Grid checkpoint limits. |
| [Batch size](batch.csv) and [full BAP1 cohort](batch-bap1.csv) | Two passes per 120-variant panel and [three runs](batch-bap1-runs.csv) on all 9,441 BAP1 variants. |
| [Recurrent state](components.csv) | Two experiments on 192 BRCA1 variants. Median time and highest allocation over three repeats. |
| [Checkpoint storage](storage.csv) | Peak allocation above the start of each pass. Three attempts per configuration. `oom` indicates an out-of-memory error. |
| [Flash memory pool](flash-pool.csv) | Two passes at each memory target on the same 192 BRCA1 variants. |

The `repeat` column starts at zero. The `pass` and `replicate` columns start at one.

[Experimental datasets and software](../THIRD_PARTY_NOTICES.md)
