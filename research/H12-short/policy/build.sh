#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD"
g++ -std=c++17 -O3 -Wall -march=native -ffp-contract=off -fno-strict-aliasing -fPIC -shared replay.cc -o replay.so.tmp
mv replay.so.tmp replay.so
