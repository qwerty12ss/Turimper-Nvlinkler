import csv,sys
prefix=sys.argv[1]
with open('data/'+prefix+'.csv') as f,open('data/'+prefix+'-summary.csv','w') as z:
 r=csv.reader(f)
 names=next(row for row in r if 'Kernel Name' in row); units=next(r)
 fields=['Kernel Name','dram__bytes_read.sum','dram__bytes_write.sum','lts__t_sector_hit_rate.pct','sm__cycles_active.avg.pct_of_peak_sustained_elapsed','sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active','launch__registers_per_thread','sm__warps_active.avg.pct_of_peak_sustained_active','smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct']
 w=csv.writer(z);w.writerow(fields)
 for row in r:
  if len(row)!=len(names):continue
  vals=[row[names.index(m)] for m in fields]
  print(vals[0].split('(')[0][:42],*vals[1:]);w.writerow(vals)
