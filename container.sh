#!/usr/bin/env bash
# Build in a pinned image, run offline. No host Python packages are needed.
set -euo pipefail
cd -- "$(dirname -- "$0")"
image=ghcr.io/weicj/vllm-2080ti-definitive@sha256:661e9b1ac745c46ed86b26cc7c962c83a481a348f6e4b0fe41295b08d7664fda
args=(--rm --init --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1
      -v "$PWD:/recipe" -w /recipe --entrypoint /bin/bash)
case "${1:-}" in
  build)
    exec docker run "${args[@]}" "$image" ./build.sh
    ;;
  build-sm86)
    shift
    exec docker run "${args[@]}" --network none "$image" -ec \
      'exec python3 -m ampere.build "$@"' bash "$@"
    ;;
  test|run|test-sm86|run-sm86)
    mode=$1
    shift
    args+=(--gpus "\"device=${GPUS:-0,1}\"" --network none --shm-size=64g --ulimit memlock=-1:-1)
    if [[ "$mode" == *-sm86 ]]; then
        args+=(-e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CUDA_VISIBLE_DEVICES=0,1)
        if [[ "$mode" == test-sm86 ]]; then
            exec docker run "${args[@]}" "$image" -ec 'exec python3 -m ampere.test "$@"' bash "$@"
        fi
        set -- --backend sm86 "$@"
    fi
    if [[ -n ${Q4_TP_CORES:-} ]]; then
        args+=(-e "Q4_TP_CORES=$Q4_TP_CORES")
    fi
    if [[ "$mode" == test ]]; then
        exec docker run "${args[@]}" "$image" -ec 'for t in tree_unit.py paths_unit.py qsa_unit.py; do python3 "$t"; done'
    fi
    args+=(-v "${MODELS:-$PWD/models}:/models:ro" -v "${INPUTS:-$PWD/inputs}:/inputs:ro")
    exec docker run "${args[@]}" "$image" -ec 'exec python3 run.py --target /models/target --draft /models/draft --image /inputs/image.png --corpus /inputs/corpus.txt --task /inputs/task.txt "$@"' bash "$@"
    ;;
  *)
    echo "Usage: ./container.sh build[-sm86] | test[-sm86] | run[-sm86] --context K --arm A|B [--repeat N]" >&2
    echo "K = 256 or 512 on SM75, 128, 256 or 512 on SM86" >&2
    echo "SM86 experimental: build-sm86 --tree, test-sm86 --tree, run-sm86 --arm T|R|TR --context K" >&2
    exit 2
    ;;
esac
