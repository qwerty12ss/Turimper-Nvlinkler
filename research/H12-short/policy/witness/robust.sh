#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD"
python3 -B robust_gen.py
g++ -std=c++17 -O3 -Wall -march=native -ffp-contract=off -fno-strict-aliasing -fPIC -shared robust.cc -o robust.so.tmp
mv robust.so.tmp robust.so
