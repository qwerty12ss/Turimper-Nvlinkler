from batch.group import library, call
def bench_score(rows=128,length=262144,mode='score',selector='rank'):
    torch.cuda.set_device(0)
    torch.manual_seed(1773)
    keys=torch.randn(length,128,device=0).half()
    x=torch.randn((rows,4,128),device=0).half()
    beta=torch.randn((rows,4),device=0)
    scores=torch.empty((rows,length),device=0)
    ids=torch.empty((rows,2048),dtype=torch.int32,device=0)
    first=length-rows
    def timer(f):
        f()
        torch.cuda.synchronize(0)
        t=time.perf_counter()
        for _ in range(5):f()
        torch.cuda.synchronize(0)
        return round((time.perf_counter()-t)*200,3)
    def score(i):
        call(library(mode).batch_score,i,rows,first,length,x,keys,beta,scores)
    def rank():
        call(library(selector).batch_select,rows,first,length,scores,ids)
    def old():
        dots=torch.mm(x.view(rows*4,128),keys.T,out_dtype=torch.float32)
        call(library('rank').batch_rank,rows,first,length,dots,beta,scores,ids)
    def mm():
        return torch.mm(x.view(rows*4,128),keys.T,out_dtype=torch.float32)
    print(rows,length,'full',timer(old),'mm',timer(mm),'rank',timer(rank))
    ref=scores[:5,:first].clone()
    for i in range(4):
        t=timer(lambda:score(i))
        d=(ref-scores[:5,:first]).abs()
        print('score',i,t,'max',d.max().item(),'avg',d.mean().item())
    print('select',timer(rank))
    for j in [0,1,rows//2,rows-1]:
        expect=scores[j,:first+j+1].argsort(descending=True,stable=True)[:2048].sort().values
        assert torch.equal(ids[j],expect)
