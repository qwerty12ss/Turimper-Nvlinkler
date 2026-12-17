#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD"
python3 -B span_gen.py
g++ -std=c++17 -O3 -Wall -march=native -ffp-contract=off -fno-strict-aliasing -fPIC -shared span.cc -o span.so.tmp
mv span.so.tmp span.so
