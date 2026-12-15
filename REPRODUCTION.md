# Reproducing the experiments

## Results from the saved runs

Run `python3 scripts/results.py` from the repository root with Python 3.11
or later. It reads the [measurements](measurements/README.md) and prints
the speedups and agreement with the experimental assays. No GPU is required.

For each gene and run, we divided the fastest stock time by the time for
each caching method. Figure 2 shows the median of these three ratios.
To plot the comparisons in `runs/figures/`, run

```bash
python3 -m pip install matplotlib==3.9.2
python3 scripts/plots.py
```

## Inputs

Each panel contains reference windows and their associated variants.
This example exports 24 BRCA1 variants with the substitution at offset
2,560. Grid can reuse the first 2,048 bases with its default spacing of
1,024 bases.

```bash
python3 scripts/panels.py --list
python3 scripts/panels.py brca1-offset-2560 --out runs/example
python3 scripts/cache_preflight.py runs/example --uncapped
```

The exported FASTA and TSV show the input format. The scoring scripts
read the panels directly. Run `python3 scripts/panels.py --verify` to
check the sequence hashes against [panels.tsv](data/panels.tsv).

[Windows](data/windows.tsv) use zero-based genomic coordinates.
[Variant offsets](data/variants.tsv) are relative to the start of each
window. We used GRCh37 for BRCA1 and GRCh38 for the other genes.
See [data sources](THIRD_PARTY_NOTICES.md) for the original studies.

## Vortex

We used Evo 2 7B on an 80 GB H100 with Python 3.11 and CUDA 12.6.
Installation requires Linux, the CUDA toolkit and a C++ compiler.
The fetch command downloads the model weights and Vortex source.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools==80.9.0 wheel ninja psutil
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.8.3 --no-build-isolation
python scripts/fetch.py host
python -m pip install --no-deps --no-build-isolation external/dist/vtx-1.0.8.tar.gz
python -m pip install --no-deps evo2==0.5.5
python -m pip check
python -m unittest discover -s tests
```

To compare Grid (`fixed`) with Vortex on the BRCA1 panel above, run

```bash
python scripts/score.py brca1-offset-2560 --methods vortex fixed --out runs/example-scores
```

Each method writes scores to CSV and timings and memory usage to JSON.
We average next-base log probabilities from the second base onward on the
forward strand. The variant effect is the alternate score minus the
reference score.

## Nine-gene benchmark

SCN5A is the smallest cohort. The first command runs both Vortex baselines,
Grid, Prefix Tree and Calibrated. Add `--dry-run` to check the inputs
without loading the model.

```bash
python scripts/score.py scn5a --out runs/scn5a-r1/host
```

BioNeMo and Evo2-Flash use [Apptainer](https://apptainer.org/). Build
the images once with internet access.

```bash
bash scripts/container.sh nvidia setup
bash scripts/container.sh flash setup
```

Run the remaining backends on the same GPU.

```bash
bash scripts/container.sh nvidia scn5a --out runs/scn5a-r1/nvidia
for backend in flash_bf16 flash_native flash_native_pool40
do
    bash scripts/container.sh flash scn5a --backend "$backend" --out "runs/scn5a-r1/$backend"
done
```

For the other two runs, use fresh allocations and separate output paths.
Pass `--replicate 2` or `--replicate 3` to each scoring command. We rotated
the five processes by two places between runs.

We used batch size four for Vortex and BioNeMo. Flash batched requests
dynamically. Grid had no checkpoint size limit. Prefix Tree and Calibrated
used 512 MiB per checkpoint. Calibrated also checked a 32 GiB allocation
budget. See [benchmark.json](config/benchmark.json) for the full settings.

Scoring time includes planning. Model loading, warmup, GPU calibration
and clearing the Flash cache took place outside the timer.

## Other experiments

The [panel list](data/panels.tsv) includes the position and reuse
experiments. For example, `brca2-offset-6656` fixes the edit position
and `brca1-seed-854-n-032` groups 32 variants under one reference.

For the batch and checkpoint storage comparisons, use `--passes` to repeat
the measurement after warmup.

```bash
python scripts/score.py vhl-batch --methods fixed --batch-size 8 --passes 2 --out runs/vhl-b8
python scripts/score.py brca1-192 --methods fixed keep_views --passes 3 --out runs/storage
```

The storage experiment compares a compact copy of the checkpoint with a
view of the original allocation. Run the full trajectory controls separately
as some exhausted GPU memory.

For the BRCA1 context experiment we used one timed pass per setting,
batch size one, a 16 GiB Grid checkpoint limit and a 50% Flash memory target.

```bash
python scripts/score.py brca1-64k-centered --out runs/64k-host
bash scripts/container.sh flash brca1-64k-centered --backend flash_context --out runs/64k-flash
```

The `brca1-64k-prefix` panel adds the extra sequence before the variant.
At 128K, we ran only Grid and EvoCache-Flash after Vortex ran out of
memory in the pilot.
