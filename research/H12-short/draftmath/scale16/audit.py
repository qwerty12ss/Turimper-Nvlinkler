"""Read status only. Handles stay local and are neither printed nor persisted."""
import ctypes as C
import torch

def status(x):
    assert x.is_cuda and not torch.cuda.is_current_stream_capturing()
    torch.cuda.synchronize()
    driver=C.CDLL('libcuda.so.1')
    runtime=C.CDLL('libcudart.so.13')
    devptr=C.c_void_p
    driver.cuPointerGetAttribute.argtypes=[C.POINTER(devptr),C.c_int,devptr]
    driver.cuPointerGetAttribute.restype=C.c_int
    runtime.cudaIpcGetMemHandle.argtypes=[C.c_void_p,devptr]
    runtime.cudaIpcGetMemHandle.restype=C.c_int
    runtime.cudaGetLastError.argtypes=[]
    runtime.cudaGetLastError.restype=C.c_int
    runtime.cudaMalloc.argtypes=[C.POINTER(devptr),C.c_size_t]
    runtime.cudaMalloc.restype=C.c_int
    runtime.cudaFree.argtypes=[devptr]
    runtime.cudaFree.restype=C.c_int
    data=[s for s in torch.cuda.memory_snapshot()
          if s['address']<=x.data_ptr()<s['address']+s['total_size']]
    assert len(data)==1
    expandable=bool(data[0].get('is_expandable'))
    # CU_POINTER_ATTRIBUTE_RANGE_START_ADDR in the installed cuda.h.
    start=devptr()
    rc=driver.cuPointerGetAttribute(C.byref(start),11,devptr(x.data_ptr()))
    assert rc==0 and start.value
    handle=C.create_string_buffer(64)
    assert runtime.cudaGetLastError()==0
    vmm=runtime.cudaIpcGetMemHandle(handle,start)
    runtime.cudaGetLastError()
    legacy=devptr()
    assert runtime.cudaMalloc(C.byref(legacy),4096)==0
    try:
        regular=runtime.cudaIpcGetMemHandle(handle,legacy)
        runtime.cudaGetLastError()
    finally:
        assert runtime.cudaFree(legacy)==0
    assert runtime.cudaGetLastError()==0
    return dict(expandable=expandable,vmm_export_status=int(vmm),legacy_export_status=int(regular))
