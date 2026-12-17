#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
g++ -std=c++17 -O3 -Wall -I/usr/local/cuda/include src/profile.cpp -L/usr/local/cuda/lib64 -ldl -lcudart -o build/profile
