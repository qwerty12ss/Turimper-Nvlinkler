#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
export TURIMPER_STATE=${TURIMPER_STATE:-$HOME/.local/state/nemo75}
python_bin="$here/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
    # Original benchmark host uses a shared Python and a separate tokenizer.
    python_bin=/opt/vllm-2080ti/venv/bin/python
    export PYTHONPATH="$TURIMPER_STATE/deps${PYTHONPATH:+:$PYTHONPATH}"
fi
if [[ ! -x "$python_bin" ]]; then
    echo "Create nemo75/.venv first. See nemo75/START.md." >&2
    exit 1
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ ! -v CUDA_VISIBLE_DEVICES ]] && command -v nvidia-smi >/dev/null; then
    pair=$("$here/../turimper" pair)
    CUDA_VISIBLE_DEVICES=$(python3 -c 'import json,sys; print(",".join(json.load(sys.stdin)["uuids"]))' <<<"$pair")
    export CUDA_VISIBLE_DEVICES
fi
export OMP_NUM_THREADS=6
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
exec "$python_bin" "$@"
