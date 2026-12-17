#!/bin/bash
set -euo pipefail
test "$TEST_GPU" = 0
test "$CUDA_VISIBLE_DEVICES" = GPU-PAIR-B0
test "$PWD" = ~/ai-setup/reports/QSA-exact-1216
NCU=$(realpath ../qwen4-35b-sm75-tp2-20261204/performance/tp2-ncu-5-1214/ncu/opt/nvidia/nsight-compute/2025.3.1/ncu)
[[ $1 =~ ^data/ncu[0-9]+$ ]]
[[ ! -e $1.csv ]]
metrics="sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,dram__bytes_write.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,lts__t_sector_hit_rate.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warps_eligible.avg.per_cycle_active,launch__registers_per_thread,gpu__time_duration.sum"
# Hardware counters are driver-restricted. The process does not set application clocks or change profiling permissions.
sudo -n env LD_LIBRARY_PATH=/run/nvidia-compute-compat:/usr/local/cuda/lib64 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" TEST_GPU=0 "$NCU" --clock-control none --cache-control none --profile-from-start off --replay-mode kernel --metrics "$metrics" --csv --page raw --print-units base "$PWD/build/profile" "$@" >"$1.csv"
