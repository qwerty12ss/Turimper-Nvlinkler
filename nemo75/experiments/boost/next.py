load('measure')
load('fixed')
from statistics import median
import batch.index as index_module
from batch.group import call as op,library
rank0=library('rank')
rank1=C.CDLL(str(out/'compact_rank.so'))
rank2=C.CDLL(str(out/'long_rank.so'))
class Rank:
    def __init__(self):
        self.reset()
    def reset(self):
        self.stats=[torch.empty(2300000,dtype=torch.int32,device=d) for d in (0,1)]
        self.count=[0,0]
        self.ranges=[]
    def batch_select(self,rows,first,stride,scores,ids,stream):
        d=torch.cuda.current_device()
        if first<32768:return rank0.batch_select(rows,first,stride,scores,ids,stream)
        j=self.count[d]
        self.count[d]+=rows
        assert j+rows<=len(self.stats[d])
        self.ranges.append((d,j,rows,first))
        stats=C.c_void_p(self.stats[d].data_ptr()+4*j)
        lib,mode=(rank1,1) if first<114688 else (rank2,0)
        return lib.compact_select(mode,rows,first,stride,scores,ids,stats,stream)
    def report(self,tag):
        from collections import Counter
        a=[u[:n].cpu()for u,n in zip(self.stats,self.count)]
        result=Counter();calls=Counter()
        for d,j,n,first in self.ranges:
            x=a[d][j:j+n]
            band=first//65536
            failed=int(((x<2048)|(x>3968)).sum())
            result[band]+=n
            result[band+100]+=failed
            calls[band]+=1
            calls[band+100]+=bool(failed)
        details=[[b,result[b],result[b+100],calls[b],calls[b+100]] for b in sorted(result) if b<100]
        print(details)
        (lab/(tag+'.json')).write_text(json.dumps(details))
        self.reset()
rk=Rank()
def use_rank(yes):
    index_module.library=lambda name:rk if name=='rank' and yes else library(name)
def flags(f):
    sync()
    assert m.lib.experiment(f)==0
def run_next():
    global short,long
    flags(3)
    s.extended_slots=296
    short=measure(3840,1,'next_short')
    assert json.load(open(lab/'next_short.json'))[0]['sha256']==json.load(open(lab/'probe_short.json'))[0]['sha256']
    use_rank(True)
    long=measure(520192,3,'next_long')
    assert json.load(open(lab/'next_long.json'))[0]['sha256']==json.load(open(lab/'probe_long.json'))[0]['sha256']
    rk.report('fallback')
    print(time.strftime('%T'),free(),m.resident_average)
run_next()
