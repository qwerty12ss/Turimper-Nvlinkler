#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
for n in {0..6}; do
    glslc --target-env=vulkan1.2 -O -DMODE=$n src/query1.comp -o build/$n.spv
done
g++ -std=c++17 -O3 -Wall -Wextra -Wno-missing-field-initializers src/probe1.cpp -lvulkan -o build/probe
