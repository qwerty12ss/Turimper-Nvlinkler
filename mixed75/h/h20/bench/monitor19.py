"""Read-only NVML sampling on the two devices. Never enable during clean timings."""
from driver19 import *
import threading,csv,statistics
import pynvml as nv
def capture():
    nv.nvmlInit()
    gpus={g:nv.nvmlDeviceGetHandleByIndex(g) for g in (3,4)}
    for _,h in gpus.items():
        assert '2080 Ti' in nv.nvmlDeviceGetName(h)
    data=[]
    stop=threading.Event()
    start=clock()
    def sample():
        while not stop.is_set():
            for i,h in gpus.items():
                sm=nv.nvmlDeviceGetUtilizationRates(h)
                data.append(dict(t=clock()-start,device=i,busy_pct=sm.gpu,mem_busy_pct=sm.memory,power_W=nv.nvmlDeviceGetPowerUsage(h)/1000,
                                used_MiB=nv.nvmlDeviceGetMemoryInfo(h).used/1048576,sm_MHz=nv.nvmlDeviceGetClockInfo(h,nv.NVML_CLOCK_SM),
                                pcie_tx_KBs=nv.nvmlDeviceGetPcieThroughput(h,nv.NVML_PCIE_UTIL_TX_BYTES),pcie_rx_KBs=nv.nvmlDeviceGetPcieThroughput(h,nv.NVML_PCIE_UTIL_RX_BYTES),
                                nv0=nv.nvmlDeviceGetNvLinkState(h,0),nv1=nv.nvmlDeviceGetNvLinkState(h,1)))
            stop.wait(.1)
    agent=Agent('WSP_'+os.environ['N20']+'_11','prof19')
    t=threading.Thread(target=sample)
    windows=[]
    t.start()
    try:
        for record in list(map(json.loads,(raw/'real1/requests.jsonl').read_text().splitlines()))[:8]:
            at=clock()-start
            r,_=agent.call(record['idx'],record['p'],record['s'],record['task'])
            assert record['row']['id_hash']==r['id_hash']
            windows.append((at+r['ttft_s'],at+r['wall_s']-r['finish_ms']/1000,r['idx']))
    finally:
        stop.set();t.join()
        nv.nvmlShutdown()
    assert data
    for r in data:r['inside_decode']=next((i for t0,t1,i in windows if t0+.5<r['t']<t1),-1)
    with (D/'data/profile.csv').open('w') as f:
        writer=csv.DictWriter(f,data[0],lineterminator='\n');writer.writeheader();writer.writerows(data)
    for i in gpus:
        sample=[r for r in data if r['device']==i and r['inside_decode']>=0]
        print('PROFILE',i,len(sample),*[round(statistics.mean(r[k] for r in sample),1) for k in ('busy_pct','mem_busy_pct','power_W','used_MiB','sm_MHz','pcie_tx_KBs','pcie_rx_KBs','nv0','nv1')])
if __name__=='__main__':capture()
