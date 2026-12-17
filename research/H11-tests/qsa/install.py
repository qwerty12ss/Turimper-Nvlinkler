"""Install or restore experimental QSA variants on the *stopped* H11 test lab only.
No current production tree or static reference is ever a writable destination.
"""
from pathlib import Path
import os,json,argparse,hashlib,tempfile,ast
HERE=Path(__file__).resolve().parent
PERF=HERE.parents[1]/'qwen4-35b-sm75-tp2-20261204/performance'
REF=PERF/'tp2-H11-static-engine-1216'
TEST=PERF/'tp2-H11-tests-engine-1216'
OPS='.build/site/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py'
CG='.build/site/vllm/v1/worker/gpu/cudagraph_utils.py'
QSA='qsa10.py'
LOCKED={
    QSA:'11e4b71fe516fde903946eecb21bad96aef45cc396f702259ad2027f3c7517af',
    OPS:'6769d2cf60f87220afb9159c526ea5554f801b2eb30fd0d9329fb0fa210b0fb2',
    CG:'94061cf9914dd159ff70c34259439fa4cfef00555210fa9029d25774e585613f',
    'shard75.py':'4373a00623f84e74f9bf9327662401b194e416673edd088f2c43e1ae3f3855af',
    'libqsa10.so':'600ec684dd0d99494624167ee0bda3060f127475a7b7288f713ad4f6b0b136af',
}
STATE='.h11-qsa-install.json'
EXTRA=['h11qsa.py','libqsa11.so','audit11.so','tail11.so']
CONTROL='h11qsa.json'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def replace(s,x,y):
    if s.count(x)!=1:raise RuntimeError(('source mismatch',x))
    return s.replace(x,y)
def make(path,data):
    if path.exists() and path.read_bytes()==data:return
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as t:
        t.write(data)
        temp=Path(t.name)
    temp.chmod(0o600)
    os.replace(temp,path)
def assert_lab(dst):
    if dst not in (TEST, PERF/'tp2-H11-H11K-engine-1216') and not dst.is_relative_to(HERE/'sandboxes'):
        raise RuntimeError('Only the H11 test engine and local CPU sandboxes are allowed')
    if not (dst/'STOP').exists():raise RuntimeError('Expected STOP in a quiescent test engine')
    for f in [*LOCKED,*EXTRA,CONTROL,STATE]:
        p=dst/f
        if p.is_symlink() or not p.resolve().is_relative_to(dst):
            raise RuntimeError(('unsafe target',p))
def original():
    raw={name:(REF/name).read_bytes() for name in LOCKED}
    for path,b in raw.items():
        if sha(b)!=LOCKED[path]:raise RuntimeError(('unexpected reference SHA',path))
    return raw
def validate(dst):
    manifest=dst/STATE
    if manifest.exists():
        values=json.loads(manifest.read_text())
        if set(values['files'])!=set(LOCKED)|set(EXTRA):raise ValueError('bad installed manifest')
        existing=values['files']
    else:
        existing=LOCKED
        assert not any((dst/f).exists() for f in EXTRA+[CONTROL])
    for name,value in existing.items():
        if sha((dst/name).read_bytes())!=value:raise RuntimeError(('external changes',name))
def proof(folder,tests):
    result=None
    for t in tests:
        for rank in [0,1]:
            row=json.loads((folder/f't{t}-r{rank}.json').read_text())
            assert row['test']==t and row['rank']==rank
            assert row.get('libsha')==sha((HERE/'libqsa11.so').read_bytes()),'test binary changed'
            checks=row['checks']
            if t==8:
                assert row.get('tailsha')==sha((HERE/'tail11.so').read_bytes())
                assert checks['id_count'] and not checks['id_differences']
                order=checks['order']
                assert order in checks['valid_orders'] and order in (0,1,2)
                if result is None:result=order
                assert order==result
            if t==9:assert checks['checks'] and not checks['differences']
            if t==11:assert checks['ids'] and not checks['diff'] and checks['score_replay_bits']
    return result
def patch(src,enabled,order):
    op,qs,cg=(src[f].decode() for f in [OPS,QSA,CG])
    if 8 in enabled:
        op=replace(op,'        shard75.half(q,k_cache,page_table,visible_blocks,z,page,tp.rank_in_group,*wide.last_keys,wide.tree)',f'''        if torch.cuda.is_current_stream_capturing():
            import h11qsa
            h11qsa.score(q,k_cache,page_table,visible_blocks,z,page,tp.rank_in_group,*wide.last_keys,wide.tree,{order})
            h11qsa.captured('S',{order})
        else:
            shard75.half(q,k_cache,page_table,visible_blocks,z,page,tp.rank_in_group,*wide.last_keys,wide.tree)''')
        op=replace(op,"    if option and q.shape==(8,4,128) and q.dtype==torch.float16 and not option.startswith(\"stock_\"):",f'''    h11_b=(option=='wm_1_0' and q.shape==(8,4,128) and q.dtype==torch.float16
           and wide.active(decode_query_len) and wide.mode=='B' and torch.cuda.is_current_stream_capturing())
    if h11_b:
        import h11qsa
        h11qsa.score(q,k_cache,page_table,visible_blocks,logits,k_cache.shape[1],-1,*wide.last_keys,wide.tree,{order})
        h11qsa.captured('B',{order})
    elif option and q.shape==(8,4,128) and q.dtype==torch.float16 and not option.startswith("stock_"):''')
        op=replace(op,'        wide.overlay(q,logits)','        if not h11_b:wide.overlay(q,logits)')
    if 9 in enabled:
        # Reuse the same allocation and signal handle outside capture. Only
        # 32 KiB of extra logical storage, with no second rendezvous.
        qs=replace(qs,"self.buf=sym.empty((8,512),dtype=torch.int64,device=torch.device('cuda',torch.cuda.current_device()))",
                   '''self.pair=sym.empty((2,8,512),dtype=torch.int64,device=torch.device('cuda',torch.cuda.current_device()))
        self.buf=self.pair[0]''')
        qs=replace(qs,'self.handle=sym.rendezvous(self.buf,group)','self.handle=sym.rendezvous(self.pair,group)')
        qs=replace(qs,'    _link=SymmetricLink(get_tp_group().device_group)','''    _link=SymmetricLink(get_tp_group().device_group)
    global _h11_db
    import h11qsa
    assert JOIN=='peerhist' and not TRACE
    _h11_db=h11qsa.DoubleBuffer(_link.pair,_link.handle,_link.rank,None)''')
        qs=replace(qs,'def part_tensor(q):','''_h11_db=None
_h11_count=-1
def h11_begin():
    global _h11_count
    assert _h11_count==-1 and _h11_db is not None
    _h11_count=0
def h11_end():
    global _h11_count
    assert _h11_count==10,('expected ten ordered S layers',_h11_count)
    _h11_count=-1
    print('H11 QSA9 captured S',_link.rank,'10 publish barriers, 2 slots',flush=True)
def part_tensor(q):
    if _h11_count>=0:
        assert _h11_count<10 and _h11_db.buf.device==q.device
        return _h11_db.local[_h11_count&1]''')
        qs=replace(qs,'def merge(tp,part,out):','''def merge(tp,part,out):
    global _h11_count
    if _h11_count>=0:
        slot=_h11_count&1
        assert tp.rank_in_group==_h11_db.rank and _h11_db.local[slot] is part
        _h11_db.handle.barrier(channel=slot)
        join(part,_h11_db.peer[slot],out,1)
        _h11_count+=1
        return''')
        cg=replace(cg,'                            graph = torch.cuda.CUDAGraph()','''                            if multi and arm=='S':
                                import qsa10
                                qsa10.h11_begin()
                            graph = torch.cuda.CUDAGraph()''')
        cg=replace(cg,'                            self.graphs[desc] = graph','''                            if multi and arm=='S':
                                qsa10.h11_end()
                            self.graphs[desc] = graph''')
    if 11 in enabled:
        qs=replace(qs,'def try_prefill(q,k,t,v,z,o,m,order):\n    global _live_calls','''_h11_width=0
_h11_audit=None
def try_prefill(q,k,t,v,z,o,m,order):
    global _live_calls
    if _h11_width and z.shape[1]>=_h11_width:
        import h11qsa
        if not h11qsa.compact(q,k,t,v,z,o,m,order):return False
        if not _live_calls:print('H11 QSA11 compact prefill active',torch.cuda.current_device(),len(q),z.shape[1],flush=True)
        _live_calls+=1
        if _h11_audit is not None:h11qsa.audit(m,len(q),_h11_audit)
        return True''')
        qs=replace(qs,'    global _audit,_live_calls','''    global _audit,_live_calls,_h11_audit
    if _h11_audit is not None:
        print("H11 QSA11 rows,under,over,bad,prior_replay,compact_replay",torch.cuda.current_device(),_h11_audit.tolist(),flush=True)
        _h11_audit=None''')
        qs=replace(qs,"    EXTRA=int(cfg['extra_rows'])","""    global _h11_width,_h11_audit
    test11=json.loads(Path(__file__).with_name('h11qsa.json').read_text())
    _h11_width=int(test11['min_width'])
    assert not _h11_width or (MODE==0 and 16384<=_h11_width<=1048576)
    if _h11_width and test11.get('audit'):
        _h11_audit=torch.zeros(6,dtype=torch.int64,device='cuda')
    print('H11 QSA11 min width',torch.cuda.current_device(),_h11_width,flush=True)
    EXTRA=int(cfg['extra_rows'])""")
    out={OPS:op.encode(),QSA:qs.encode(),CG:cg.encode()}
    for n,b in out.items():ast.parse(b,filename=n)
    return out
def install(dst,enabled,order,width,audit,simulate=False):
    assert_lab(dst)
    validate(dst)
    src=original()
    updates=patch(src,enabled,order)
    if simulate:return updates
    for name,data in updates.items():make(dst/name,data)
    if enabled:
        for name in EXTRA:make(dst/name,(HERE/name).read_bytes())
        make(dst/CONTROL,json.dumps(dict(min_width=width if 11 in enabled else 0,audit=audit)).encode())
        data=dict(enabled=sorted(enabled),order=order,files={n:sha((dst/n).read_bytes()) for n in list(LOCKED)+EXTRA})
        make(dst/STATE,json.dumps(data,indent=2).encode())
    else:
        for n in EXTRA+[STATE,CONTROL]:(dst/n).unlink(missing_ok=True)
    validate(dst)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('engine',type=Path)
    parser.add_argument('--enable',type=int,nargs='+',choices=(8,9,11),default=[])
    parser.add_argument('--width',type=int,default=49152)
    parser.add_argument('--audit',action='store_true')
    parser.add_argument('--results',type=Path,default=HERE/'results')
    args=parser.parse_args()
    enabled=set(args.enable)
    assert args.width==0 or 16384<=args.width<=1048576
    order=proof(args.results,enabled)
    install(args.engine.resolve(),enabled,order,args.width,args.audit)
    print('H11 QSA installed',sorted(enabled),'tail order',order,'min width',args.width if 11 in enabled else 0)
if __name__=='__main__':main()
