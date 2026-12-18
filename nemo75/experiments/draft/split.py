def separate(m):
    sync()
    m.lib.release_verify()
    for r,upper in m.remote.items():
        for k,peer in zip((6,7,11,12),upper):
            if peer is not None:
                w=m.refs[r*21+k]
                assert w.shape[0]==peer.shape[0]*2
                t=w.chunk(2)[0].clone()
                t.upper=peer
                m.refs[r*21+k]=t
                del w
                torch.cuda.empty_cache()
    sync()
    torch.cuda.empty_cache()
    memory()
def reattach(m,tag):
    rebind(m,tag)
    set_remote(m)
    m.lib.capture(1)
    return Verifier(m,5)
separate(m)
v=reattach(m,'split')
importlib.reload(bp)
check_win(m,v)
memory()
