#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
: "${Y:?Supply a private build directory}"
export Q="$PWD/src/h5_qsa_h.cu" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$Y" data
bash build.sh mix half20 mirror zero
bash short.sh
bash lt.sh
bash sparse_live.sh
bash live.sh h2
bash c24.sh
