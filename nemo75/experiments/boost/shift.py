"""Transfer the draft KV (not target KV) to rebalance the ranks."""
from contextlib import contextmanager
import types
def rebalance(d):
    sync()
    p=s.spec.draft
    idx=p.index
    if idx.kv.device.index!=d:
        idx.kv=idx.kv.to(d)
        idx.table.copy_(torch.tensor([idx.kv.data_ptr(),idx.keys.data_ptr()],dtype=torch.int64))
        sync()
        torch.cuda.empty_cache()
    print('draft KV',idx.kv.device,'free',free())
    @contextmanager
    def remote(self,limit,budget=1536,sink=64):
        end=self.m.pos-1
        assert not self.skipped and 0<=sink<budget<end and end+limit<idx.limit
        original=idx.table.clone()
        skip=end-budget
        views=[]
        for src in (idx.kv,idx.keys):
            dst=torch.empty((budget+limit,src.shape[1]),device=0,dtype=src.dtype)
            dst[:sink].copy_(src[:sink])
            dst[sink:budget].copy_(src[sink+skip:end])
            views.append(dst)
        pointers=torch.tensor([v.data_ptr() for v in views],dtype=torch.int64)
        try:
            idx.table.copy_(pointers)
            sync()
            self.skipped=skip
            yield
        finally:
            self.skipped=0
            sync()
            idx.table.copy_(original)
            sync()
    p.window=types.MethodType(remote,p)
def run_shift(text,tag,limit=768):
    data=[]
    for d,slots in [(0,296),(1,296),(1,304),(1,300),(1,304),(1,296),(0,296)]:
        rebalance(d)
        s.extended_slots=slots
        for depth in (2,5,5):
            r=observe(text,depth,limit)
            assert m.resident_average==slots
            if data:assert r['sha256']==data[0]['sha256']
            data.append(dict(d=d,slots=slots,free=free(),**r))
            (lab/(tag+'.json')).write_text(json.dumps(data,indent=2))
