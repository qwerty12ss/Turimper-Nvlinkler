#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
d="${TURIMPER_STATE:-$HOME/.local/state/nemo75}"
ns="$d/nsys/bin/opt/nvidia/nsight-systems/2025.3.2/target-linux-x64/nsys"
[[ "$1" =~ ^[a-z0-9_]+$ && "$2" =~ ^[0-9]+$ ]]
path="$d/prof/boost_$1"
test ! -e "$path.nsys-rep"
sudo -n "$ns" profile -s none --cpuctxsw=none --trace=none --gpu-metrics-devices=3,4 --gpu-metrics-set=tu10x --gpu-metrics-frequency=3000 -o "$path" /usr/bin/sleep "$2" >"$path.log" 2>&1 || { tail "$path.log";exit 1; }
"$ns" export --type=sqlite --output="$path.sqlite" "$path.nsys-rep" >>"$path.log" 2>&1 || { tail "$path.log";exit 1; }
python3 experiments/profile/metrics.py "boost_$1" >"experiments/boost/hw_$1.json"
grep -E 'SMs Active|Tensor Active|DRAM Read|PCIe RX' "experiments/boost/hw_$1.json"
