"""Private event measurements, not used as clean speed samples."""
from driver19 import *
import numpy as np,csv,statistics
rec=json.loads((raw/'real1/requests.jsonl').read_text().splitlines()[1])
out=[]
for turn,arms in enumerate([['WSP_11','WSP_2_11','WSP_4_11','WSP_8_11','WSP_16_11','WSP_32_11'],['WSP_32_11','WSP_16_11','WSP_8_11','WSP_4_11','WSP_2_11','WSP_11']]):
    for arm in arms:
        client=Agent(arm,'event'+str(turn)+arm)
        r,_=client.call(rec['idx'],rec['p'],rec['s'],rec['task'])
        assert r['id_hash']==rec['row']['id_hash']
        for rank in [0,1]:
            arr=np.load(raw/r['tag']/f'times{rank}.npy')
            assert len(arr)>=int(r['windows'])
            out.append(dict(arm=arm,turn=turn,rank=rank,n=len(arr),median=np.median(arr),mean=arr.mean(),p95=np.percentile(arr,95)))
        if client.bank:client.bank.close()
        client.s.close()
with (D/'data/events.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
for arm in arms:print('event',arm,statistics.median(r['median'] for r in out if r['arm']==arm),flush=True)
