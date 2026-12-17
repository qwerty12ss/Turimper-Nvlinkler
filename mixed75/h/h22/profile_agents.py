"""One private trajectory, instrumented separately from throughput runs. Read-only counters."""
from driver19 import *
from deferred import drain
import nvprobe
import numpy as np,csv,statistics
rec=json.loads((raw/'real1/requests.jsonl').read_text().splitlines()[1])
batch=sys.argv[1]
active=int(sys.argv[2])
def csvfile(name,rows):
    with (D/'data'/f'{batch}-{name}.csv').open('w') as fout:
        w=csv.DictWriter(fout,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
events=[];samples=[];cost=[]
for turn,arms in enumerate([(0,1,active),(active,1,0)]):
    for bits in arms:
        arm=f'event{batch}m{bits}x{turn}'
        os.environ.update(H22_BITS=str(bits),H22_DEFER='1',H22_RATE='1' if bits==1 else '.5',H22_LOSS='soft' if bits==1 else 'edge',H22_PERIOD='128')
        client=Agent('WSP_11',arm)
        with nvprobe.report() as data:
            tic=clock()
            r,_=client.call(rec['idx'],rec['p'],rec['s'],rec['task'])
        assert r['id_hash']==rec['row']['id_hash']
        drain(D,raw,arm)
        h=json.loads((D/'results'/f'{arm}.jsonl').read_text())['h22']
        cost.append(dict(bits=bits,turn=turn,windows=r['windows'],ttft_s=r['ttft_s'],window_ms=r['window_ms'],
            cpu_ms=h.get('cpu_ms'),install_ms=h.get('install_ms'),publications=h.get('publishes'),publish_ms=h.get('publish_ms'),trained=h.get('trained_windows')))
        for item in data:
            x=item['t']-tic
            item.update(bits=bits,turn=turn,t=x,inside=int(r['ttft_s']+.5<x<r['wall_s']-r['finish_ms']/1000))
            samples.append(item)
        for rank in [0,1]:
            arr=np.load(raw/r['tag']/f'times{rank}.npy')
            assert len(arr)>=int(r['windows'])
            events.append(dict(bits=bits,turn=turn,rank=rank,n=len(arr),median=np.median(arr),mean=arr.mean(),p95=np.percentile(arr,95)))
        client.bank.close();client.s.close()
        csvfile('events',events);csvfile('nvml',samples);csvfile('cost',cost)
for b in (0,1,active):print('event',b,statistics.median(r['median'] for r in events if r['bits']==b))
