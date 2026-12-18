def compare_rank():
    from batch.group import library, call
    torch.manual_seed(7)
    for n in [2049,2079,2577,4096]:
        batch=min(n-2048,33)
        for k in range(3):
            scores=torch.randn(batch,n,device=0)
            if k==1:scores.zero_()
            if k==2:scores=scores.round()
            y=torch.empty((batch,2048),dtype=torch.int32,device=0)
            call(library("rank").batch_select,batch,n-batch,n,scores,y)
            scores.masked_fill_(torch.arange(n,device=0)[None]>=torch.arange(n-batch+1,n+1,device=0)[:,None],-torch.inf)
            ref=scores.argsort(dim=1,descending=True,stable=True)[:,:2048].sort(dim=1).values
            assert torch.equal(y,ref)
    print('topk OK')
compare_rank()
