#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if systemctl is-active --quiet local-model-router.service || systemctl --user is-active --quiet turimper-nemo75; then
  echo "model pair busy" >&2
  exit 1
fi
pair=$(../turimper check qwen|python3 -c 'import json,sys; print(",".join(json.load(sys.stdin)["uuids"]))')
export CUDA_VISIBLE_DEVICES="$pair"
exec numactl -N1 --preferred=1 "$PWD/env.sh" -i experiments/boost/worker.py "$@"
