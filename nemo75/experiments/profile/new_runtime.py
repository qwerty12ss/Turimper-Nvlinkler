run('experiments/profile/swap.py')
import decode.propose as prop
import decode.runtime as rt
importlib.reload(prop)
importlib.reload(rt)
importlib.reload(bi)
importlib.reload(bs)
for idx in m.indices.values():idx.__class__=bi.Index
bsession.__class__=bs.BatchedSession
session=bsession
session.spec.__class__=rt.Speculation
session.spec_limit=262144
session.spec.draft=pr=prop.Proposer(m,v,draft,4,path=STATE/'prof/longpropose.so')
swap(m,session,'wide')
check_win(m,v,3,8300)
cache.check(True)
torch.cuda.empty_cache()
memory()
