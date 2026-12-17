"""Post-softmax top8 and optional joint planner. Parent gate only, no service."""
import bench as B
from bench import *
import sys
import types
from dataclasses import dataclass
os.environ.update(PERF11=str(PERF),BASE11=str(REF))
sys.path.insert(0,str(ROOT/'reports/H11-tests/compute'))
import core
@dataclass(frozen=True)
class Opt:
    name:str='H11K'
    code:int=0

def output(n):
    z=lambda *dims:new_raw((n,*dims))
    y={'p':torch.zeros((n,8,8),device='cuda',dtype=torch.float32),'id':z(8,8),'src':z(8,8),
       'logical':z(64),'original':z(64),'plan':z(64,4),'cnt':z(6),'stats':z(3)}
    return y
def pointers(y,n):
    # Keep tensors alive in Pair.out and materialise all row pointers before capture.
    return [[t[i].data_ptr() for t in y.values()] for i in range(n)]
def launcher(x,y,stt,v,part,trace=False):
    for (a,renorm,pad,fmt,fallback),(p,ids,src,logical,orig,plan,cnt,stats) in zip(x,y):
        if not trace:orig=None
        if not v.code:check(ctrl(a,p,ids,src,renorm,pad,1,stt))
        else:check(test(a,p,ids,src,renorm,pad,fmt,logical,orig,plan,cnt,stats,fallback,v.code,stt))
        if v.code<800:check(B.maskroute(ids,fmt,logical,orig,plan,cnt,stats,fallback,stt))
def cases(r):
    xs=core.load_x(r)
    mask=json.loads((ROOT/'qwen4-fp8-sm75-tp2/mixed75/mask30.json').read_text())
    def make(x,fmt,n=True,pad=None):
        backup=int(np.flatnonzero(fmt<0)[0])
        return (x,int(n),pad,torch.from_numpy(fmt).cuda(),backup)
    real=[]
    for i in range(40):
        w=torch.from_numpy(core.bf16_to_f16[core.weight(i,'mlp.gate')]).contiguous().cuda()
        assert w.shape==(256,2048)
        f=np.full(256,-1,dtype='i4')
        f[mask[i]]=np.arange(len(mask[i]),dtype='i4')
        for x in xs:real.append(make(torch.nn.functional.linear(x,w),f.copy()))
    assert len(real)==120 and torch.isfinite(torch.stack([t[0] for t in real])).all()
    z=real[0][0]
    specials=[torch.zeros_like(z),torch.arange(2048,device='cuda').view(8,256).half(),
              torch.full_like(z,float('-inf')),torch.randint(-4,5,(8,256),device='cuda').half()]
    x=torch.randn_like(z)
    x[3,77]=float('inf');x[5,0]=float('nan');x[7,4]=float('-inf')
    specials.append(x)
    for k in (0,1,7,8,126,127,128,255):
        t=torch.zeros_like(z);t[:,k]=.125;t[:,255-k]=.125
        specials.append(t)
    pad=torch.tensor([0,0,1,0,1,0,1,1],dtype=torch.bool,device='cuda')
    allpad=torch.ones_like(pad)
    pure8=np.full(256,-1,dtype='i4')
    pure4=np.arange(256,dtype='i4');pure4[-1]=-1
    tests=list(real)
    for x in specials:
        tests.extend((make(x,pure4),make(x,pure8,False),make(x,pure4,True,pad),make(x,pure8,True,allpad)))
    for x,n,_,fmt,backup in real[::4]:tests.append((x,0,pad,fmt,backup))
    return tests
def data_ptrs(inputs):
    return [(x.data_ptr(),n,pad.data_ptr() if pad is not None else None,fmt.data_ptr(),b) for x,n,pad,fmt,b in inputs]
def compare(a,b):
    # Fresh zero storage. Every case gets a separate [64,4] task buffer including inactive suffix.
    diff={}
    for k in a:
        x=a[k].view(torch.int32)
        y=b[k].view(torch.int32)
        assert x.shape==y.shape
        diff[k]=int((x!=y).count_nonzero())
    return diff
def sort_score(z):
    return (z['positive'],z['median'],z['floor'],z['wins'])
def main(out):
    global ctrl,test
    torch.manual_seed(51021)
    streams=B.init('sum')
    ref=REF/'.build/site/vllm/select7_exact.so'
    assert sha(ref)=='36d756ac952eb1b33803bdf18fa3b10543cca0caf6969b5e43cdd1bd380b9302'
    assert ref.with_name('select7.choice').read_text().strip()=='exact_1'
    ctrl=op(ct.CDLL(str(ref)),'top8',[P]*4+[I,P,I,P])
    test=op(ct.CDLL(str(BASE/'opt.so')),'select12_call',[P]*4+[I]+[P]*7+[I,I,P])
    vs=[Opt()]+[Opt(('fused_' if w==8 else 'top_')+str(100*w+10*m+u),100*w+10*m+u)
         for w in (1,4,8) for m in range(4) for u in (1,8)]
    checks=[];series={};keep=[]
    for r,s in enumerate(streams):
        with torch.cuda.device(r),torch.cuda.stream(s):
            inputs=cases(r);n=len(inputs);keep.append(inputs)
            x=data_ptrs(inputs)
            for v in vs:
                t=output(n)
                launcher(x,pointers(t,n),s.cuda_stream,v,'topjoin',True)
                if v.code==0:
                    refy=t
                    assert torch.isfinite(t['p']).all()
                    assert int(t['cnt'][:,0].max())<=64
                d=compare(refy,t)
                checks.append(dict(gpu=r+3,variant=v.name,rows=n*8,bitdiff=sum(d.values()),**d))
                if any(d.values()):print('FAIL',checks[-1],flush=True)
            series[r]=[x[tag+3:117:3] for tag in range(3)]
            assert all(len(sl)==38 for sl in series[r])
            s.synchronize()
    csvfile(out/'checks.csv',checks)
    vs=[v for v in vs if all(not e['bitdiff'] for e in checks if e['variant']==v.name)]
    print('passed',len(vs)-1,'of 24 variants,',n,'input matrices/rank',flush=True)
    assert vs[0].name=='H11K' and len(vs)>1
    B.run=launcher
    rows=[]
    def measure(vs,stage,rounds):
        for tag,k in enumerate((128,256,512)):
            c=B.Pair.__new__(B.Pair);c.k=k;c.streams=streams;c.data={};c.out={}
            ties=[]
            for r,s in enumerate(streams):
                with torch.cuda.device(r),torch.cuda.stream(s):
                    c.data[r]=series[r][tag]
                    for v in vs:
                        t=output(38);ties.append(t)
                        c.out[r,v.name]=pointers(t,38)
            raw=c.test(vs,'topjoin',rounds,1,9,14753,stage)
            for row in raw:
                for key in ('base','us','saved'):row[key]/=38
            rows.extend(raw)
            csvfile(out/'raw.csv',rows)
            print(stage,k,'ok',flush=True)
    measure(vs,'screen',9)
    screen=scores(summary(rows),'topjoin','screen')
    final=vs[:1]
    for prefix in ('top_','fused_'):
        pool=[v for v in vs if v.name.startswith(prefix)]
        if pool:final.append(max(pool,key=lambda v:sort_score(screen[v.name])))
    measure(final,'verify',17)
    stats=summary(rows);csvfile(out/'summary.csv',stats)
    ranking=scores(stats,'topjoin','verify')
    selected={}
    for v in final[1:]:
        a=ranking[v.name];print('winner',v.name,a,flush=True)
        passed=a['floor']>0.015 and a['minwins']>=10 and a['wins']>=75
        selected[v.name]=dict(code=v.code,passed=passed,**a)
    (out/'choice.json').write_text(json.dumps(selected,indent=2)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))
