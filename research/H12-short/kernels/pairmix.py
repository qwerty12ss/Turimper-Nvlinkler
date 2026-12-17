"""Grouped W2 reads pairs prepared in the W13 epilogue, without a separate packing kernel."""
from campaign4 import *
from gen_pairmix import variants
def evaluate(d,y,stt,v,part,trace=False):
    C.launch(d,y,stt,v,part,trace)
    if trace and v.merged!=100:
        # Reverse only for the diagnostic intermediate comparison, never during timing.
        pack=v.merged-110000
        assert pack in (1,2)
        a=y['act']
        raw=a.view(64,16//pack,4,pack,2,2).permute(0,1,3,4,2,5).contiguous()
        a.copy_(raw.view_as(a))
def main(out):
    begin(out)
    lib=ct.CDLL(str(BASE/'pairmix.so'))
    p13,p2=choice13(lib,'paired13'),choice13(lib,'paired2')
    ref13,ref2=C.united,C.combined
    C.united=lambda *args: (ref13 if args[-2]==100 else p13)(*args)
    C.combined=lambda *args: (ref2 if args[-2]==41610 else p2)(*args)
    candidates=[CONTROL]
    for key,p,s,d,m in variants():
        candidates.append(Step(f'pack{p}_skip{s}_u{d}_cache{m}',merged=100 if p==0 else 110000+p,grouped=key))
    contest(out,candidates,evaluate,lambda v:v.merged)
if __name__=='__main__':main(Path(sys.argv[1]))
