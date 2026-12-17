"""CPU-only archived-route demand under the unmodified 6912-slot FP8 seed. No prompts."""
import csv
from cache_cpu import *
rows=[]
for k in (128,256,512):
    raw=np.load(PERF/f'tp2-sm75-1213/T{k}/routes.npy',mmap_mode='r')
    state=seed()
    count=[]
    for ids in raw:
        m,_=step(state,ids.astype('i4'))
        count.append(m[1:39])
    per=np.stack(count)
    assert np.array_equal(state[IDX[1:39],STAT[1:39]+2],per.sum(0))
    miss=per.sum(1)
    hits=int(state[IDX[1:39],STAT[1:39]].sum())
    nmiss=int(miss.sum())
    item=dict(k=k,windows=len(raw),layer_calls=per.size,hit_layers=int((per==0).sum()),
              one_layers=int((per==1).sum()),heavy_layers=int((per>1).sum()),
              hit_windows=int((miss==0).sum()),one_windows=int((miss==1).sum()),
              heavy_windows=int((miss>1).sum()),max_miss_window=int(miss.max()),peak_index=int(np.argmax(miss)),
              p95_miss_window=int(np.percentile(miss,95,method='higher')),
              p99_miss_window=int(np.percentile(miss,99,method='higher')),
              unique_hits=hits,unique_misses=nmiss,
              fp8_hit_percent=100*hits/(hits+nmiss),
              missed_layers_percent=100*(per>0).sum()/per.size,
              mean_miss_window=nmiss/len(miss),
              mean_bytes_window_rank=nmiss*(1048576+524288+16384+8192)/len(miss))
    rows.append(item)
    print(k,'windows',len(raw),'misses',nmiss,'rate',round(item['fp8_hit_percent'],4),
           'mean/window',round(item['mean_miss_window'],4),flush=True)
with (HERE/'archive_pressure.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
