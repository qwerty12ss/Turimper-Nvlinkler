from pathlib import Path
import hashlib
here=Path(__file__).parent.resolve()
r=here.parents[2]/'qwen4-fp8-sm75-tp2'/'mixed75/h/h5/route75.cu'
s=r.read_text()
old='  if(t<64)logical[t]=(e>=256 || fmt[e]>=0)?(first==256?fallback:first):(int)e;'
new='''  if(t<64){
    // n[0] remains the task count. n[2..5] are two uint2 masks of 32 slots each.
    bool valid=e<256, nv=valid && fmt[e]>=0;
    unsigned mv=__ballot_sync(0xffffffff,valid),mn=__ballot_sync(0xffffffff,nv);
    if(!lane)reinterpret_cast<uint2*>(n+2)[w]=make_uint2(mv,mn);
    logical[t]=(!valid||nv)?(first==256?fallback:first):(int)e;
  }'''
assert s.count(old)==1
(here/'route_masks.cuh').write_text(s.replace(old,new).replace('join64','joinmask12').replace('prepare_joint','prepare_mask12'))
print(r.name,hashlib.sha256(r.read_bytes()).hexdigest())
