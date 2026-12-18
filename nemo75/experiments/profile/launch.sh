#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
name=$1
shift
[[ $name =~ ^[a-z0-9_]+$ ]]
if systemctl is-active --quiet local-model-router.service || systemctl --user is-active --quiet turimper-nemo75; then
  echo "pair busy" >&2
  exit 1
fi
pair=$(../turimper check qwen|python3 -c 'import json,sys; print(",".join(json.load(sys.stdin)["uuids"]))')
dir=${TURIMPER_STATE:-$HOME/.local/state/nemo75}
mkdir -p "$dir/prof"
systemd-run --user --unit="nano-$name" --working-directory="$PWD" --setenv=CUDA_VISIBLE_DEVICES="$pair" --setenv=NEMO_SLOTS="${NEMO_SLOTS:-288}" --setenv=NEMO_COMPACT="${NEMO_COMPACT:-0}" --setenv=NEMO_PAGED="${NEMO_PAGED:-0}" --setenv=NEMO_ELASTIC="${NEMO_ELASTIC:-0}" --setenv=NEMO_HOST_NODE="${NEMO_HOST_NODE:-}" --property=UMask=0077 --property=StandardOutput=append:"$dir/prof/$name.log" --property=StandardError=inherit --property=RuntimeMaxSec=5400 numactl -N1 --preferred=1 "$PWD/env.sh" experiments/profile/campaign.py "$@"
