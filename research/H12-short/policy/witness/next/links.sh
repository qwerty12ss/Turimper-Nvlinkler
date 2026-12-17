#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD"
python3 -B link_gen.py
g++ -std=c++17 -O3 -Wall -march=native -ffp-contract=off -fno-strict-aliasing -fPIC -shared links.cc -o links.so.tmp
mv links.so.tmp links.so
