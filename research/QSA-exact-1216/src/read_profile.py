import csv,sys
def value(d,n):
 try:return float(d.get(n,'').replace(',',''))
 except ValueError:return None
name=sys.argv[1]
ks=list(map(int,sys.argv[2:]))
out=[];i=-1
with open('data/'+name+'.csv') as fp:
 it=csv.reader(fp)
 keys=next(row for row in it if 'Kernel Name' in row)
 unit=next(it)
 for row in it:
   if len(row)!=len(keys) or row==keys:continue
   d=dict(zip(keys,row))
   kernel=d['Kernel Name'].split('<')[0].split('(')[0].split()[-1]
   if kernel=='three':i+=1;mode='control'
   elif kernel=='three_exact':mode='B4'
   m=dict(k=ks[i],gpu='05:00',layer=23,mode=mode,kernel=kernel)
   for alias,met in dict(ns='gpu__time_duration.sum',sm='sm__throughput.avg.pct_of_peak_sustained_elapsed',dram='gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed',read='dram__bytes_read.sum',write='dram__bytes_write.sum',tensor='sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active',L2='lts__t_sector_hit_rate.pct',occ='sm__warps_active.avg.pct_of_peak_sustained_active',long_score='smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct',eligible='smsp__warps_eligible.avg.per_cycle_active',regs='launch__registers_per_thread').items():
    m[alias]=value(d,met)
   m['barrier']=value(d,'smsp__warp_issue_stalled_barrier_per_warp_active.pct')
   out.append(m)
assert i==len(ks)-1
with open('data/'+name+'-summary.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
