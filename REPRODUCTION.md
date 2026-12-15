# Reproducing the experiments

## Start with the saved runs

You can check the main results on a laptop with Python 3.11. From the
repository root, run

```bash
python3 scripts/results.py
python3 scripts/overview.py
```

The first script uses the three matched runs for each gene. For example,
for each VHL run, it takes the shortest time among Vortex, BioNeMo and
stock Evo2-Flash and divides it by Grid's time in that run. The reported
speedup is the median of those three ratios. The README figure answers a
slightly different question. It shows how much time we saved on each
backend compared with running that same backend without EvoCache.

The second script redraws that figure. To plot the speedups, memory, token
counts, position and reuse experiments, BRCA1 context lengths and Flash
memory settings, install Matplotlib and run

```bash
python3 -m pip install matplotlib==3.9.2
python3 scripts/plots.py
```

The plots go in `runs/figures/`. The [measurements guide](measurements/README.md)
explains which runs went into each comparison.

## Look at the inputs

A panel is the set of reference windows and variants used together in one
experiment. A reference family consists of one window and all the variants
scored against it. For a small example, take the 24 BRCA1 variants with the
edit at offset 2,560.

```bash
python3 scripts/panels.py --list
python3 scripts/panels.py brca1-offset-2560 --out runs/example
python3 scripts/cache_preflight.py runs/example --uncapped
```

Grid places a checkpoint every 1,024 bases. The last checkpoint before
this edit is at 2,048. You can see how that changes by adding
`--checkpoint-spacing 512` to the last command. The preflight reports
input counts and an estimate of the space needed for one checkpoint.

The exported FASTA and TSV show the format for supplying your own paired
sequences. The GPU runner reads the included panels directly, so you can
skip the export when running the benchmarks. To rebuild all panels in
memory and compare them with the original ordered sequence hashes, run
`python3 scripts/panels.py --verify`.

## Score a panel with Vortex

We used Evo 2 7B on a single 80 GB H100 with Python 3.11 and CUDA 12.6.
These commands assume Linux, a CUDA toolkit and a C++ compiler. Building
FlashAttention from source can take some time. The first download also
includes the model weights.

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

The tests run on CPU. For a first GPU run, compare Grid with ordinary
Vortex scoring on the same small panel.

```bash
python scripts/score.py brca1-offset-2560 --methods vortex fixed --out runs/example-scores
```

Each method writes a CSV of reference, alternate and variant scores and
a JSON file with timing and memory measurements. We calculate a sequence
score by averaging the next-base log probabilities on the forward strand,
starting at the second base. We subtract the reference score from the
alternate score to get the variant effect.

## Run the cross-gene comparison

SCN5A is the smallest full panel. The following command runs Vortex,
Vortex with FP32 likelihoods, Grid, Prefix Tree and Calibrated. Add
`--dry-run` to check the inputs and method selection without loading the model.
Use a new output directory for each run.

```bash
python scripts/score.py scn5a --out runs/scn5a-r1/host
```

The other two backends use [Apptainer](https://apptainer.org/). Prepare
their images once on a machine with internet access and enough disk space
for the images and converted weights. All three backends use the same
source checkpoint.

```bash
bash scripts/container.sh nvidia setup
bash scripts/container.sh flash setup
```

On the same GPU, run each configuration in a separate process.

```bash
bash scripts/container.sh nvidia scn5a --out runs/scn5a-r1/nvidia
for backend in flash_bf16 flash_native flash_native_pool40
do
    bash scripts/container.sh flash scn5a --backend "$backend" --out "runs/scn5a-r1/$backend"
done
```

For a matched repeat, use a fresh allocation, add `--replicate 2` or
`--replicate 3` to each scoring command and change the output paths.
We rotated the five processes by two places between runs. We used batch
size four for Vortex and BioNeMo. Flash batches requests dynamically.

We timed each pass after warmup, with the model already on the GPU.
Scoring time includes planning. Loading the model, fitting Calibrated's
cost estimates and clearing the Flash cache happened outside the timer.
The nine-gene runs used Grid without a checkpoint size limit. Prefix Tree
and Calibrated had a **512 MiB limit per checkpoint**. Calibrated also
checked a 32 GiB allocation budget. The
[benchmark settings](config/benchmark.json) keep these choices explicit.

## Change one part of the experiment

For the position and reuse experiments, swap in a panel such as
`brca2-offset-6656` or `brca1-seed-854-n-032`. The latter contains 32
variants sharing one reference. For the batch comparison, we timed two
passes on each 120-variant panel and reported the second.

```bash
python scripts/score.py vhl-batch --methods fixed --batch-size 8 --passes 2 --out runs/vhl-b8
python scripts/score.py brca1-192 --methods fixed keep_views --passes 3 --out runs/storage
```

The storage comparison keeps the scoring method fixed and changes whether
the final checkpoint gets its own compact copy. The other controls on this
panel include `fixed_recompute`, `cache_aggregate`, `split_aggregate`,
`cache_trajectory`, `split_trajectory` and `keep_trajectory`.
Run the full-trajectory controls separately. Some attempts exhausted
GPU memory even on the H100.

For the longer BRCA1 windows we used batch size one and a 50% Flash memory
target. The example below adds sequence on both sides of the edit. The
`brca1-64k-prefix` panel adds the extra DNA before the edit.

```bash
python scripts/score.py brca1-64k-centered --out runs/64k-host
bash scripts/container.sh flash brca1-64k-centered --backend flash_context --out runs/64k-flash
```

Vortex ran out of memory in our 128K pilot. The 128K panels therefore
run Grid and EvoCache-Flash only. Each context setting had one timed run.
