from batch.group import grouped, organize
from reference import unpack, activation
def check_group(m,rows=1024,layer=5,modes=range(5),name='divide',uniform=False):
    torch.manual_seed(200)
    bank=m.banks[layer][0]
    x=torch.randn(rows,768,device=0).half()
    prob=torch.softmax(torch.randn(rows,10,device=0),dim=-1)
    weights=torch.tensor(profile[str(layer)],device=0,dtype=torch.float32)
    if uniform:weights.fill_(1)
    ids=torch.multinomial(weights,rows*10,replacement=True).view(rows,10)
    parts=organize(ids)
    order=parts[1]
    result={}
    for mode in modes:
        out,h,y,jobs=grouped(bank,parts,prob,x,mode,True,name)
        if not result:
            for j in [0,len(order)//2,len(order)-1]:
                idx=order[j].item()
                e=ids.flatten()[idx].item()
                a,b=bank.host[e].to(0)
                c,d=bank.scales[e]
                r=activation(unpack(a,c,2048,768) @ x[idx//10].float()).half()
                s=unpack(b,d,768,2048) @ r.float()
                print('error',e,(h[j]-r).abs().max().item(),(y[j]-s).abs().max().item(),s.abs().max().item())
                torch.testing.assert_close(y[j],s,atol=.0005,rtol=.01)
            ref=out
        torch.testing.assert_close(out,ref,atol=.0001,rtol=.001)
        del out,h,y,jobs
        torch.cuda.synchronize(0)
        t=time.perf_counter()
        for _ in range(5):grouped(bank,parts,prob,x,mode,name=name)
        torch.cuda.synchronize(0)
        result[mode]=round((time.perf_counter()-t)*200,3)
    print(rows,layer,uniform,result)
check_group(m)
