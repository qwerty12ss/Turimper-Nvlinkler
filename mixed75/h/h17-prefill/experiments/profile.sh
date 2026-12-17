#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bin=${1:-ref}
# Counter replay on a single explicitly visible device, never set clocks.
test "$(nvidia-smi --query-gpu=name -i "$CUDA_VISIBLE_DEVICES" --format=csv,noheader)" = "NVIDIA CMP 50HX"
metrics=sm__issue_active.avg.pct_of_peak_sustained_elapsed,smsp__inst_executed.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,dram__bytes_write.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warps_eligible.avg.per_cycle_active,launch__registers_per_thread,launch__waves_per_multiprocessor,gpu__time_duration.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum
for stall in long_scoreboard short_scoreboard lg_throttle mio_throttle barrier math_pipe_throttle wait not_selected; do metrics+=,smsp__warp_issue_stalled_${stall}_per_warp_active.pct; done
sudo -n CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" "$N" --clock-control none --cache-control all --target-processes application-only --replay-mode kernel --metrics "$metrics" --launch-skip 1 --launch-count 1 --csv --page raw --print-units base "$B/$bin" 0 > "$bin.ncu.csv" 2>"$bin.ncu.log"
