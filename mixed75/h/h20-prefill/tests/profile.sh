set -eu
metrics=l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,lts__t_sectors_srcunit_tex_op_read.sum
for i in "$@";do
  for d in 0 1;do
   out="$Y/profile-$i-$d"
   sudo -n env LD_LIBRARY_PATH="$HOME/.local/share/weicj-post4-trio-20261210/engine/driver/580.178.04:/usr/local/cuda/lib64" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" "$N" --clock-control none --cache-control all --replay-mode kernel --section SpeedOfLight --section Occupancy --section WarpStateStats --section SchedulerStats --metrics "$metrics" --launch-skip 2 --launch-count 1 -o "$out" "$Y/ncu-$i" "$d" >"$out.log" 2>&1 || { tail -7 "$out.log";exit 1; }
   sudo -n chown "$(id -u):$(id -g)" "$out.ncu-rep"
   "$N" -i "$out.ncu-rep" --csv --page raw --print-units base >"$out.csv"
   echo "$i" "$d" ok
  done
done
