"""Primary NV2 pair only. Samples aren't cumulative traffic counters."""
import csv,os,time,sys,pynvml as n
n.nvmlInit()
handles=[n.nvmlDeviceGetHandleByIndex(i) for i in [3,4]]
assert ','.join(n.nvmlDeviceGetUUID(h) for h in handles)==os.environ['QNV_DEVICES']
c=csv.writer(sys.stdout,lineterminator='\n')
c.writerow('epoch,monotonic_ns,gpu,util,mem_busy,MiB,sm_MHz,dram_MHz,tx_KBs,rx_KBs,link_width,gen,W,C'.split(','))
while True:
 for i,h in enumerate(handles):
    u=n.nvmlDeviceGetUtilizationRates(h)
    c.writerow([time.time(),time.monotonic_ns(),i+3,u.gpu,u.memory,n.nvmlDeviceGetMemoryInfo(h).used//1048576,n.nvmlDeviceGetClockInfo(h,n.NVML_CLOCK_SM),n.nvmlDeviceGetClockInfo(h,n.NVML_CLOCK_MEM),n.nvmlDeviceGetPcieThroughput(h,n.NVML_PCIE_UTIL_TX_BYTES),n.nvmlDeviceGetPcieThroughput(h,n.NVML_PCIE_UTIL_RX_BYTES),n.nvmlDeviceGetCurrPcieLinkWidth(h),n.nvmlDeviceGetCurrPcieLinkGeneration(h),n.nvmlDeviceGetPowerUsage(h)/1000,n.nvmlDeviceGetTemperature(h,n.NVML_TEMPERATURE_GPU)])
 sys.stdout.flush()
 time.sleep(.05)
