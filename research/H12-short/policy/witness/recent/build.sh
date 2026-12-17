#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD"
python3 -B gen.py
g++ -std=c++17 -O3 -Wall -march=native -ffp-contract=off -fno-strict-aliasing -fPIC -shared recent.cc -o recent.so.tmp
mv recent.so.tmp recent.so
