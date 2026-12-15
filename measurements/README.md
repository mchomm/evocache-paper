# Measurements

## Nine-gene comparison

[cross-gene.csv](cross-gene.csv) has one row for each combination of gene,
run and method. The three runs per gene each contain 11 configurations.
Compare methods within a run before summarizing across runs.

| Method in the CSV | Scoring implementation |
| --- | --- |
| `vortex`, `vortex_fp32` | Vortex with native or FP32 likelihood calculation |
| `fixed`, `adaptive`, `scheduled` | Grid, Prefix Tree and Calibrated |
| `nvidia` | NVIDIA BioNeMo |
| `flash_native_pool40_bulk` | Stock Evo2-Flash with a 40% memory target |
| `flash_prefix_cached`, `flash_prefix_recompute` | EvoCache-Flash with prefix cache reads enabled or disabled, both at 40% |
| `flash_native_bulk`, `flash_bf16_bulk` | Stock Evo2-Flash with native or BF16 projections, both at 85% |

Peak allocated memory is the highest allocation PyTorch recorded during
the scoring pass. It includes model weights and the Flash memory pool.
The 40% setting controls the engine's memory target. It does not set
a maximum size for an individual checkpoint.

[tokens.csv](tokens.csv) gives the token counts from the first matched
run. Grid counts the inputs it avoids processing. Flash reports how many
tokens the engine served from its cache. Both use the same denominator,
including reference windows. [planning.csv](planning.csv) gives the
planning times in seconds at the precision reported in the paper. Those
times are already included in the scoring times.

## Variant scores and assays

[effects.csv](effects.csv) contains alternate minus reference scores for
all 37,264 variants in the first matched run. Join on `gene` and `variant_id`
with [targets.tsv](../data/targets.tsv). An assay is an experiment that
measures how a variant affects function.

For the seven genes with binary outcomes, a value of 1 indicates loss of
function. We calculate AUROC using the negative of the model score so a
larger value predicts loss of function. For BRCA1, the negative class
includes intermediate variants. We keep unlabelled variants for timing
and omit them from the assay comparison. For BRCA2 and TP53, we provide
the ranks of the continuous measurements with ties averaged. We retain
the original score direction, so the TP53 correlations are negative.

The `effect_spearman_vs_vortex` column in the main CSV compares a
method's ranking with Vortex's ranking of the same variants. It answers
a separate question from agreement with the assay.

## Additional experiments

| Files | What changed |
| --- | --- |
| [position](position.csv) | The same 24 variants per gene at eight offsets in 8,192-base windows. `min_offset` is the number of bases before the edit. |
| [reuse](reuse.csv) | One to 128 variants per reference, using two sets of nested subsets. Checkpoint depth was limited to 4,096 bases. |
| [brca1-context](brca1-context.csv) | The same 3,893 variants at 8K, 64K and 128K. The 95% intervals for AUROC differences use 2,000 paired resamples of genomic positions. |
| [context-sweep](context-sweep.csv) | A separate 16-variant panel for each of LDLR and SCN5A. We extended either side of the edit and compared Grid with 512 MiB and 3 GiB checkpoint limits. |
| [batch](batch.csv) and [batch-bap1](batch-bap1.csv) | Both passes on the three 120-variant panels. The separate BAP1 file gives the rounded full-cohort measurements from the paper. |
| [components](components.csv) | Two blocks of 192 BRCA1 variants comparing ways of computing the final recurrent state. Split execution recomputes the prefix. Cache execution reuses it. |
| [storage](storage.csv) | Additional peak allocation above the start of each scoring pass on the 192-variant panel. `oom` indicates an out-of-memory failure. |
| [flash-pool](flash-pool.csv) | Stock Flash at three memory targets on the same 192 variants, with two passes per target. |

The position, reuse and context sweeps count `repeat` from zero. The
other files count passes and replicates from one.

## Input format

[panels.tsv](../data/panels.tsv) lists the panels, assemblies and sequence
hashes. BRCA1 uses GRCh37 and all other genes use GRCh38. Each header in
[reference.fa](../data/reference.fa) records the assembly, chromosome and
zero-based start of one contiguous stretch of the reference genome.
[windows.tsv](../data/windows.tsv) gives the zero-based start of each
window. [variants.tsv](../data/variants.tsv) records the substitution
and its zero-based offset within that window. The two `order` columns
preserve the order in which reference and alternate sequences were
passed to the model.

The [panel loader](../scripts/panels.py) checks the SHA-256 hash of
each reconstructed FASTA, using one header line and one sequence line
per record with LF line endings. The [source studies](../THIRD_PARTY_NOTICES.md)
describe how the original experimental measurements were obtained.
