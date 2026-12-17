import threading,contextlib,time
import pynvml as nv
def fields(h):
    row={}
    try:
        vs=nv.nvmlDeviceGetFieldValues(h,[(a,b)for a in (138,139) for b in (0,1)])
        for v in vs:
            key=('tx' if v.fieldId==138 else 'rx')+str(v.scopeId)
            val=None
            if not v.nvmlReturn:
                k={0:'dVal',1:'uiVal',2:'ulVal',3:'ullVal',4:'sllVal'}.get(v.valueType)
                if k:val=getattr(v.value,k,None)
            row[key]=val
            row[key+'_rc']=v.nvmlReturn
    except nv.NVMLError:pass
    for link in (0,1):
        try:
            a,b=nv.nvmlDeviceGetNvLinkUtilizationCounter(h,link,0)
            rc=0
        except nv.NVMLError as err:
            rc=int(err.value);a=b=None
        row[f'legacy{link}_rc']=rc
        row[f'legacy{link}_rx']=a
        row[f'legacy{link}_tx']=b
    return row
@contextlib.contextmanager
def report():
    nv.nvmlInit()
    gpus={g:nv.nvmlDeviceGetHandleByIndex(g) for g in (3,4)}
    for _,h in gpus.items():assert '2080 Ti' in nv.nvmlDeviceGetName(h)
    data=[];errors=[]
    stop=threading.Event()
    def sample():
        try:
            while not stop.is_set():
                for device,h in gpus.items():
                    sm=nv.nvmlDeviceGetUtilizationRates(h)
                    data.append(dict(t=time.perf_counter(),device=device,busy_pct=sm.gpu,mem_busy_pct=sm.memory,power_W=nv.nvmlDeviceGetPowerUsage(h)/1000,
                        used_MiB=nv.nvmlDeviceGetMemoryInfo(h).used/1048576,sm_MHz=nv.nvmlDeviceGetClockInfo(h,nv.NVML_CLOCK_SM),
                        pcie_tx_KBs=nv.nvmlDeviceGetPcieThroughput(h,nv.NVML_PCIE_UTIL_TX_BYTES),pcie_rx_KBs=nv.nvmlDeviceGetPcieThroughput(h,nv.NVML_PCIE_UTIL_RX_BYTES),
                        nv0=nv.nvmlDeviceGetNvLinkState(h,0),nv1=nv.nvmlDeviceGetNvLinkState(h,1),**fields(h)))
                stop.wait(.1)
        except Exception as e:errors.append(e)
    t=threading.Thread(target=sample);t.start()
    try:yield data
    finally:
        stop.set();t.join();nv.nvmlShutdown()
    if errors:raise errors[0]
    assert data
