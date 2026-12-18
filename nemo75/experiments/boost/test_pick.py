def test_pick():
    from batch.group import call
    lib=C.CDLL(str(out/'decide_test.so'))
    torch.manual_seed(100)
    for d in (0,1):
        with torch.cuda.device(d):
            x=torch.empty((6,262144),device=d)
            guesses=torch.arange(6,dtype=torch.int32,device=d)
            scratch=torch.empty(3072*3,device=d)
            host=torch.empty(12,pin_memory=True,dtype=torch.int32)
            for i in range(6):
                x.normal_()
                if i==1:x.round_()
                if i==2:x.fill_(-torch.inf)
                if i==3:
                    x[:,523]=torch.nan
                    x[:,310:312]=torch.nan
                if i==4:
                    x.zero_()
                    x[:,::2]=-0.
                if i==5:x[:,218470:]=torch.inf
                for rows in range(2,7):
                    host.fill_(-1)
                    call(lib.check_pick,rows,x,guesses,scratch,host)
                    torch.cuda.synchronize(d)
                    assert torch.equal(host[:rows],x[:rows].argmax(dim=-1).cpu())
                    assert torch.equal(host[6:6+rows],guesses[:rows].cpu())
            print("native argmax synthetic tie and NaN checks",d)
test_pick()
