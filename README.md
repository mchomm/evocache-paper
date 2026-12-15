# EvoCache

Code and data for *EvoCache: Prefix Reuse for Genomic Variant Scoring*.

We looked at how much faster we could score genomic variants with
[Evo 2](https://github.com/ArcInstitute/evo2) by reusing the computation
shared between a reference sequence and its variants. We implemented
prefix caching in [Vortex](https://github.com/Zymrael/vortex) and
[Evo2-Flash](https://github.com/evo-design/evo2_flash), and included
NVIDIA BioNeMo as a third baseline.

For a given variant, we score two sequences that may differ by only one
base. If that base is near the end of the sequence, most of the work we do
to score the reference gets repeated for the variant. Since Evo 2 reads
from left to right, we can save the model state and scores partway through
the reference and pick up from there for any variant that starts with the
same stretch of DNA. We call that stretch the *prefix*.

## How much time does this save?

We scored **37,264 variants across nine genes**. Each gene was run three
times on an H100, with all methods scoring the same 8,192-base windows on
the same GPU within a run. The figure compares each implementation with
its own baseline.

![Median scoring times and percentage reductions for nine genes. Grid saved 24% to 50% relative to Vortex. EvoCache-Flash saved 29% to 55% relative to Evo2-Flash.](figures/timing.svg)

The difference between BRCA1 and VHL is a good example of why the workload
matters. BRCA1 had 3,893 variants spread across 1,326 reference windows.
For VHL, just three windows covered all 2,268 variants. Grid cut scoring
time by about a quarter on BRCA1 and by half on VHL. We also varied the
[mutation position](measurements/position.csv) and the
[number of variants per reference](measurements/reuse.csv) separately.
In general, we saw larger gains when more variants shared a longer prefix.

In the paper we also compare both methods with the fastest of the three
stock implementations in each run. Across genes, the median speedup ranged
from **1.10× to 1.67× for Grid** and **1.35× to 2.24× for EvoCache-Flash**.
The scores differed slightly across implementations, so we checked both
the variant rankings and how well the scores agreed with experimental
measurements.

## Try it on BRCA1

From the repository root, run the following with Python 3.11 or later.
Neither command needs a GPU or the model weights.

```bash
python3 scripts/cache_preflight.py brca1 --uncapped
python3 scripts/results.py
```

The first command shows where Grid would save checkpoints. Each BRCA1
variant shares its first 4,096 bases with the reference. Across 3,893
variants, that saves 15,945,728 input tokens, or 37.3% of the work measured
in tokens. The time saved is smaller because saving and restoring a
checkpoint also takes time.

The second command calculates the speedups above and compares the
variant scores with the assays. The [reproduction guide](REPRODUCTION.md)
walks through running the model, changing the cache settings and redrawing
the figures.

## Implementation

* [Grid and Prefix Tree](scripts/prefix_planner.py) choose prefixes at
  regular intervals or by looking for shared branches in the sequences.
* [Calibrated](scripts/prefix_schedule.py) uses timings from the GPU to
  estimate which groups are worth caching.
* [EvoCache-Flash](scripts/flash_prefix_scoring.py) uses the prefix cache
  in vLLM and combines the saved scores with those for the rest of the sequence.

The [measurements](measurements/README.md) include the individual runs,
per-variant scores and results for longer BRCA1 windows. See
[third-party notices](THIRD_PARTY_NOTICES.md) for the original assays,
reference sequences and software.
