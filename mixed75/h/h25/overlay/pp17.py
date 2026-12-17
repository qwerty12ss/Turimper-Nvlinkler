"""Opt-in for the H17 single-request TP2 lab. No hooks on graph verification."""
import ctypes as C
from pathlib import Path
import torch

_root = Path(__file__).parent
_scan = _compact = _dense = None
_mode = 0


def _bind(path, name, args):
    function = getattr(C.CDLL(str(path)), name)
    function.argtypes = args + [C.c_void_p]
    function.restype = C.c_int
    return function


_hits = None
def begin(cfg):
    global _hits
    _hits = [0,0,0] if cfg.get("audit") else None
    global _mode, _scan, _compact, _dense
    _mode = 0
    choice = cfg.get("prefill17", 0)
    if choice not in (1, 2, 3) or torch.cuda.get_device_capability() != (7, 5):
        return
    if cfg.get("gdn14") != "packed" or cfg.get("q14") != "01":
        return
    ptr, integer = C.c_void_p, C.c_int
    if choice & 1 and _scan is None:
        _scan = _bind(_root / "pp17_scan.so", "run", [ptr]*7 + [C.c_float])
    if choice & 2 and _compact is None:
        lib = _root / "pp17_index.so"
        _dense = _bind(lib, "dense", [ptr]*6 + [integer]*4)
        _compact = _bind(lib, "compact", [ptr]*7 + [integer]*4)
    _mode = choice


def finish():
    global _mode, _hits
    if _hits is not None:
        print("PP17 routes",torch.cuda.current_device(),_mode,*_hits,flush=True)
    _hits = None
    _mode = 0


def _launch(function, tensors, *args):
    if _hits is not None:
        _hits[0 if function is _scan else 1 if function is _dense else 2] += 1
    code = function(*(x.data_ptr() for x in tensors), *args,
                    torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError(f"SM75 prefill CUDA launch failed ({code})")


def scan(name, args, kwargs):
    # gdn14 has already matched the input addresses to the packed producer.
    if not (_mode & 1) or name != "gdn_forward" or kwargs or len(args) != 7:
        return None
    q, k, v, gate, beta, state, scale = args
    if (state is None or q.shape != (1, 4608, 8, 128) or k.shape != q.shape
            or v.shape != (1, 4608, 16, 128) or gate.shape != v.shape[:3]
            or beta.shape != gate.shape or state.shape != (1, 16, 128, 128)
            or not q.is_cuda or q.device.index != torch.cuda.current_device()
            or torch.cuda.is_current_stream_capturing()):
        return None
    if any(x.dtype != torch.float16 for x in (q, k, v)) or any(
            x.dtype != torch.float32 for x in (state, gate, beta)):
        return None
    if any(x.device != q.device or not x.is_contiguous() for x in args[:6]):
        return None
    if q.data_ptr() % 16 or k.data_ptr() % 16:
        return None
    result = torch.empty_like(v)
    _launch(_scan, (*args[:6], result), float(scale))
    return [result, state]


def select(q, k, table, vis, logits, ids, scratch, order, threshold, original_select):
    # This hook is inside H17's existing fused75 branch, before the TP gather.
    if not (_mode & 2) or order != 2 or threshold != 49152:
        return False
    rows, width = logits.shape
    if (not q.is_cuda or q.device.index != torch.cuda.current_device()
            or torch.cuda.is_current_stream_capturing()
            or not 0 < rows <= 4096 or rows % 16 or width % 64
            or not 4608 <= width <= 137216 or q.shape != (rows, 4, 128)
            or k.ndim not in (3, 4) or k.shape[1] != 576 or k.shape[-1] != 128
            or k.stride(1) != 128 or k.stride(-1) != 1
            or (k.ndim == 4 and k.shape[2] != 1)
            or not 576 * 128 <= k.stride(0) < 2**31 or k.stride(0) % 8
            or table.ndim != 2 or table.shape[0] != 1 or table.shape[1]*576 < width
            or vis.numel() != rows or ids.shape != (rows, 512)
            or scratch.nbytes < (1 << 20) or logits.nbytes > (64 << 20)):
        return False
    if (q.dtype != torch.float16 or k.dtype != q.dtype or logits.dtype != torch.float32
            or scratch.dtype != torch.uint8 or any(x.dtype != torch.int32 for x in (table, vis, ids))
            or k.device != q.device or any(x.device != q.device or not x.is_contiguous()
                                           for x in (q, table, vis, logits, ids, scratch))
            or any(x.data_ptr() % 32 for x in (q, k, scratch, logits))):
        return False
    shape = (rows, width, k.stride(0), k.shape[1])
    if width < threshold:
        _launch(_dense, (q, k, table, vis, logits, scratch), *shape)
        original_select(logits, vis, ids)
    else:
        _launch(_compact, (q, k, table, vis, logits, ids, scratch), *shape)
    return True
