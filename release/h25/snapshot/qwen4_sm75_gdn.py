"""Only on the isolated H7 L + H9 SM75 worker import path."""
import os
os.environ['VLLM_QWEN4_SM75_GDN_WARPS']='4'
from pipeline12b import gdn_forward as _dense, gdn_forward_varlen as _packed, gdn_forward_varlen_checkpoints as _check
_seen=set()
def _logged(f):
    def forward(*a,**kw):
        if f not in _seen:
            print("H11 GDN carry",'shift4',f.__name__,flush=True)
            _seen.add(f)
        import boot14
        if boot14.duo and a and 4608 in a[0].shape:
            import pipeline12c
            os.environ['VLLM_QWEN4_SM75_GDN_WARPS']='8'
            try:
                boot14.count+=1
                if boot14.cfg.get('gdn14'):
                    import gdn14
                    return gdn14.forward(f,a,kw)
                return getattr(pipeline12c,f.__name__)(*a,**kw)
            finally:os.environ['VLLM_QWEN4_SM75_GDN_WARPS']='4'
        return f(*a,**kw)
    return forward
gdn_forward,gdn_forward_varlen,gdn_forward_varlen_checkpoints=map(_logged,(_dense,_packed,_check))
