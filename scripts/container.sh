#!/usr/bin/env bash
# Run the Flash and BioNeMo backends in their own Apptainer environments.
set -euo pipefail
cd "$(dirname "$0")/.."
backend=${1:-}
case "$backend" in
    flash) config=config/flash/runtime.json ;;
    nvidia) config=config/benchmark.json ;;
    *) echo "Usage: $0 {flash|nvidia} {setup|PANEL [options]}" >&2; exit 2 ;;
esac
shift
read -r image uri < <(python3 -c '
import json, sys
c = json.load(open(sys.argv[1]))["container"]
print(c["image"], c["uri"])' "$config")

mkdir -p containers "tmp/$backend" "cache/$backend" envs
export APPTAINERENV_XDG_CACHE_HOME="/workspace/cache/$backend"
export APPTAINERENV_HF_HOME="/workspace/cache/$backend/huggingface"
export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_HF_DATASETS_OFFLINE=1
export APPTAINERENV_PYTHONNOUSERSITE=1
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export APPTAINERENV_OMP_NUM_THREADS=2 APPTAINERENV_MKL_NUM_THREADS=2
common=(--cleanenv --containall --bind "$PWD:/workspace" --bind "$PWD/tmp/$backend:/tmp" --pwd /workspace)
if [[ $backend == flash ]]; then
    export APPTAINERENV_PYTHONPATH=/workspace/envs/evo2-flash-extra:/workspace/external/evo2_flash
    export APPTAINERENV_VLLM_ENABLE_V1_MULTIPROCESSING=0
    export APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn
    export APPTAINERENV_MAX_JOBS=2 APPTAINERENV_TORCHINDUCTOR_COMPILE_THREADS=1
fi

if [[ ${1:-} == setup ]]; then
    python3 scripts/fetch.py "$backend"
    if [[ ! -f $image ]]; then
        apptainer pull "$image" "$uri"
    fi
    if [[ $backend == flash ]]; then
        read -r version index < <(python3 -c '
import json
c = json.load(open("config/flash/runtime.json"))
print(c["versions"]["torchcodec"], c["package_index"])')
        apptainer exec "${common[@]}" "$image" python3 -m pip install --no-cache-dir --no-deps \
            --target /workspace/envs/evo2-flash-extra --upgrade "torchcodec==$version" --index-url "$index"
    fi
    exit 0
fi
if [[ ! -f $image ]]; then
    echo "Prepare this image with bash scripts/container.sh $backend setup" >&2
    exit 1
fi
if [[ $backend == nvidia ]]; then
    set -- "$@" --backend nvidia
elif [[ " $* " != *" --backend "* && " $* " != *" --backend="* ]]; then
    set -- "$@" --backend flash_native_pool40
fi
exec apptainer exec "${common[@]}" --nv "$image" python3 scripts/score.py "$@"
