from pathlib import Path

import os,sys,time,csv
import pynvml as n
n.nvmlInit()
lab=Path(os.environ['lab'])
eng=Path(os.environ['eng'])
cards=[n.nvmlDeviceGetHandleByIndex(i) for i in [3,4]]
assert all('2080 Ti' in n.nvmlDeviceGetName(x) for x in cards)
def optional(f,*a):
 try:return f(*a)
 except n.NVMLError:return ''
with open(lab/'bus.csv','a',buffering=65536) as f:
 w=csv.writer(f)
 if not f.tell():w.writerow("epoch tag gpu rx_KBs tx_KBs gen lanes power_W core_C sm_MHz mem_MHz used_MiB".split())
 last=0
 while not (lab/'endwatch').exists():
    s=time.monotonic()
    try:tag=(eng/'job').read_text().strip()
    except Exception:tag=''
    for i,h in enumerate(cards,3):
        at=time.time()
        rx=optional(n.nvmlDeviceGetPcieThroughput,h,n.NVML_PCIE_UTIL_RX_BYTES)
        tx=optional(n.nvmlDeviceGetPcieThroughput,h,n.NVML_PCIE_UTIL_TX_BYTES)
        w.writerow([round(at,6),tag,i,rx,tx,optional(n.nvmlDeviceGetCurrPcieLinkGeneration,h),optional(n.nvmlDeviceGetCurrPcieLinkWidth,h),round(n.nvmlDeviceGetPowerUsage(h)/1000,3),n.nvmlDeviceGetTemperature(h,0),n.nvmlDeviceGetClockInfo(h,1),n.nvmlDeviceGetClockInfo(h,2),n.nvmlDeviceGetMemoryInfo(h).used//1048576])
    if s-last>1.0:f.flush();last=s
    time.sleep(max(.001,.025+s-time.monotonic()))
