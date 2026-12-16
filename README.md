# EvoCache

Code and data for *EvoCache: Prefix Reuse for Genomic Variant Scoring*. 

We looked at how much faster we could score genomic variants with
[Evo 2](https://github.com/ArcInstitute/evo2) by reusing the computation
shared between a reference sequence and its variants. We implemented
prefix caching in [Vortex](https://github.com/Zymrael/vortex) and
[Evo2-Flash](https://github.com/evo-design/evo2_flash), and included
NVIDIA BioNeMo as a third baseline.

For a given nucleotide variant, we score two sequences that may differ by only one
base. If that base is near the end of the sequence, most of the work we do
to score the reference gets repeated for the variant. Since Evo 2 reads
from left to right, we can save the model state and scores partway through
the reference and pick up from there for any variant that starts with the
same stretch of DNA. We call that stretch the *prefix*.

## How much time does this save?

We scored **37,264 variants across nine genes** using 8,192-base windows.
We ran each gene three times on an H100. EvoCache-Flash was the fastest
implementation in all 27 runs.

![Grid was 1.10 to 1.67 times as fast as the fastest baseline across the nine genes. EvoCache-Flash was 1.35 to 2.24 times as fast.](figures/speedup.png)

*Figure 2 from the paper. For each run, we compared Grid and EvoCache-Flash
with the fastest of Vortex, BioNeMo and Evo2-Flash. Bars show the median
speedup across the three runs and error bars show the range.*

## Reproducing the results

With Python 3.11 or later, you can calculate the speedups and compare the
variant scores with the experimental data directly from the saved runs.

```bash
python3 scripts/results.py
```

The [reproduction guide](REPRODUCTION.md) covers model setup and plotting.
Individual runs and variant scores are in [measurements/](measurements/README.md).
