"""Install one approved variant into a *stopped disposable H11 test copy* only."""
import os,sys,stat,argparse,csv,tempfile,json,hashlib
from pathlib import Path
assert __debug__
home=Path(__file__).parent.resolve()
parser=argparse.ArgumentParser()
parser.add_argument('engine',type=Path);parser.add_argument('stage',type=int,choices=[6,7,10,12])
parser.add_argument('variant',nargs='?')
parser.add_argument('--dry-run',action='store_true')
parser.add_argument('--allow-slower',action='store_true')
parser.add_argument('--undo',action='store_true')
args=parser.parse_args()
dst=args.engine.resolve()
assert dst.parent==home.parents[1]/'qwen4-35b-sm75-tp2-20261204'/'performance'
assert dst.name.startswith('tp2-H11-') and 'engine' in dst.name and dst.is_dir()
assert args.dry_run or (dst/'STOP').exists(), 'Stop the isolated test engine first'
step=args.stage;v=dst/'.build/site/vllm';backup=dst/f'.h11-compute-{step}'
def digest(data):
    return None if data is None else hashlib.sha256(data).hexdigest()
def old(path):
    assert not path.is_symlink() and path.resolve().is_relative_to(dst)
    return path.read_bytes() if path.exists() else None
def atomic(path,data):
    if data is None:
        path.unlink()
        return
    with tempfile.NamedTemporaryFile('wb',dir=path.parent,delete=False) as t:
        t.write(data)
        if path.exists():os.fchmod(t.fileno(),stat.S_IMODE(path.stat().st_mode))
    os.replace(t.name,path)
if args.undo:
    info=json.loads(old(backup/'manifest.json'))
    for entry in info:
        assert digest(old(dst/entry['file']))==entry['after'], 'Changed after install, restore in reverse order'
    for i,entry in enumerate(info):
        payload=old(backup/str(i))
        assert digest(payload)==entry['before']
        if not args.dry_run:atomic(dst/entry['file'],payload)
    if not args.dry_run:
        for i in range(len(info)):
            (backup/str(i)).unlink(missing_ok=True)
        (backup/'manifest.json').unlink();backup.rmdir()
    print('H11 rollback',step,'dry-run' if args.dry_run else 'ok')
    raise SystemExit
assert not backup.exists(), 'Already installed'
def choose():
    if args.dry_run:
        return args.variant or {6:'ba_first',7:'exact_1',10:'skip',12:'carry'}[step]
    labels={6:['qkvz_ba'],7:['top8'],10:['fp8tile'],12:['scan_4608','scan_1024','scan_'+str(sum([1,2,3,4,5,7,8,11,127,128,129,255,256,257]))]}[step]
    paths=set()
    for line in (home/f'results{step}'/'pass.sha256').read_text().splitlines():
        sha,path=line.split()
        assert Path(path).name==path and digest((home/path).read_bytes())==sha,'Stale or changed micro-test'
        paths.add(path)
    assert {'core.py',f'bench{step}.py','runtime.sh'}.issubset(paths)
    if step==7:assert {'top7.py','select7_exact.so','select7_fast.so'}.issubset(paths)
    if step==12:assert {'pipeline12.so','pipeline12b.so'}.issubset(paths)
    rows=[]
    for case in labels:
        with (home/f'results{step}'/f'{case}-summary.csv').open() as f:
            rows.extend(csv.DictReader(f))
    valid=[]
    for name in set(row['variant'] for row in rows)-{'H10'}:
        if args.variant and name!=args.variant:continue
        obs=[r for r in rows if r['variant']==name]
        if len(obs)!=len(labels)*2:continue
        if {(r['case'],r['gpu']) for r in obs}!={(c,g) for c in labels for g in ('3','4')}:continue
        if any(int(r['bitdiff'])!=0 or int(r['rounds'])<3 for r in obs):continue
        main=[r for r in obs if r['case']==labels[0]]
        if not args.allow_slower and any(float(r['saving_us'])<=0 or int(r['wins'])*2<=int(r['rounds']) for r in main):continue
        valid.append((min(float(r['saving_us']) for r in main),name))
    if not valid:raise SystemExit('No passing variant on both GPUs (try --allow-slower only for an exact but slower run)')
    return max(valid)[1]
name=choose();changes={}
def patch(file,a,b):
    s=changes.get(file) or old(file)
    s=s.decode();assert s.count(a)==1,(file.name,a[:40],s.count(a))
    changes[file]=s.replace(a,b).encode()
def add(file,data):
    assert old(file) is None
    changes[file]=data
if step==6:
    assert name in ('ba_first','qkvz_first')
    m=v/'models/qwen4_exp/nvidia/model.py'
    g=v/'model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py'
    a='self.linear_attn = QwenGatedDeltaNetAttention(\n                config,\n'
    patch(m,a,a+'                overlap_ba_proj=True,\n')
    s=old(g).decode()
    start=s.index('        elif self._ba_stream is None:')
    stop=s.index('        use_fused_gdn_spec_decode =',start)
    main='            mixed_qkvz, _ = self.in_proj_qkvz(qkvz_in)\n'
    aux='''            with torch.cuda.stream(self._ba_stream):
                self._ba_stream.wait_event(start)
                ba, _ = self.in_proj_ba(hidden_states)
                done.record(self._ba_stream)
'''
    patch(g,s[start:stop],'''        elif self._ba_stream is None or num_tokens!=8 or not torch.cuda.is_current_stream_capturing():
            mixed_qkvz, _ = self.in_proj_qkvz(qkvz_in)
            ba, _ = self.in_proj_ba(hidden_states)
        else:
            if not getattr(self,'_h11_logged',False):
                print("H11 BA K7 capture '''+name+'''",flush=True)
                self._h11_logged=True
            start,done=self._ba_events
            current=torch.cuda.current_stream()
            start.record(current)
'''+(aux+main if name=='ba_first' else main+aux)+'''            current.wait_event(done)

''')
elif step==7:
    kind,i=name.split('_')
    assert kind in ('exact','fast') and int(i) in range(8)
    for f in ('top7.py','select7_'+kind+'.so'):add(v/f,(home/f).read_bytes())
    add(v/'select7.choice',(name+'\n').encode())
    a='    torch.ops._moe_C.topk_softmax(\n'
    patch(v/'_custom_ops.py',a,'''    if e_score_correction_bias is None and gating_output.shape==(8,256):
        from vllm.top7 import try_top7
        if try_top7(gating_output,topk_weights,topk_ids,token_expert_indices,renormalize,is_padding):
            return
'''+a)
elif step==10:
    assert name=='skip'
    m=dst/'mixed.py'
    patch(m,' global bank,stats,lib,joint_lib',' global bank,stats,lib,joint_lib,fp8_filter,fp8_ignored')
    patch(m,' bank={}\n',' bank={}\n fp8_filter={}\n fp8_ignored={}\n')
    a="  bank[l]=(views,emap.cuda(),p.layout['seed'][l][0])\n"
    patch(m,a,a+"  fp8_filter[l]=torch.arange(256,dtype=torch.int32,device='cuda').masked_fill(bank[l][1]>=0,-1)\n  if ids:fp8_ignored[l]=ids[0]\n")
    f=v/'model_executor/layers/fused_moe/experts/fused_humming_moe.py'
    a='        moe_kwargs1, moe_kwargs2, scatter_idx = self.prepare_humming_moe_kwargs(\n'
    patch(f,a,'''        prefilter = None
        if (part is not None and helper is None and not direct and expert_map is None
                and k7_routes.pool.hot.live and topk_ids.shape == (4608,8)
                and not self.w2_applies_router_weights):
            topk_ids=original_routes
            prefilter=mixed.fp8_filter[layer]
            # Preserve the -1 padding semantics of split(). A row with all
            # IDs negative would otherwise leave its destination uninitialized.
            from vllm.model_executor.layers.fused_moe.router.base_router import get_moe_padding_mask
            if get_moe_padding_mask(topk_ids.shape[0]) is not None:
                topk_ids=torch.where(topk_ids>=0,topk_ids,mixed.fp8_ignored[layer])
            if not getattr(mixed, '_h11_logged', False):
                print('H11 skip FP8 dummy prefill 4608',flush=True)
                mixed._h11_logged=True
'''+a)
    patch(f,'filter_map=helper.filter if helper else None,','filter_map=helper.filter if helper else prefilter,')
    a='        self.humming_forward(\n            "w13",\n            inputs=inputs,\n            weight=w1,\n            input_scale=input_scale,\n            input_scale_2=input_scale_2,\n            outputs=buffers["gate_up_output"],\n            **moe_kwargs1,'
    patch(f,a,'        if prefilter is not None:\n            buffers["gate_up_output"].zero_()\n'+a)
    patch(f,'            expert_map=expert_map,\n            outputs=output,\n            num_valid_tokens=valid_tokens,','            expert_map=expert_map if prefilter is None else prefilter,\n            outputs=output,\n            num_valid_tokens=valid_tokens,')
elif step==12:
    assert name in ('carry','shift1','shift2','shift4')
    chosen='pipeline12b' if name.startswith('shift') else 'pipeline12'
    count=name[-1] if name.startswith('shift') else '2'
    add(dst/(chosen+'.so'),(home/(chosen+'.so')).read_bytes())
    f=dst/'qwen4_sm75_gdn.py'
    a='from pipeline9 import gdn_forward, gdn_forward_varlen, gdn_forward_varlen_checkpoints'
    patch(f,a,'''import os
os.environ['VLLM_QWEN4_SM75_GDN_WARPS']='''+repr(count)+'''
from '''+chosen+''' import gdn_forward as _dense, gdn_forward_varlen as _packed, gdn_forward_varlen_checkpoints as _check
_seen=set()
def _logged(f):
    def forward(*a,**kw):
        if f not in _seen:
            print("H11 GDN carry",'''+repr(name)+''',f.__name__,flush=True)
            _seen.add(f)
        return f(*a,**kw)
    return forward
gdn_forward,gdn_forward_varlen,gdn_forward_varlen_checkpoints=map(_logged,(_dense,_packed,_check))''')
info=[]
for file,data in changes.items():
    if file.suffix=='.py':compile(data,file.name,'exec')
    info.append(dict(file=str(file.relative_to(dst)),before=digest(old(file)),after=digest(data)))
if not args.dry_run:
    backup.mkdir(mode=0o700)
    for i,file in enumerate(changes):
        payload=old(file)
        if payload is not None:atomic(backup/str(i),payload)
    atomic(backup/'manifest.json',json.dumps(info,indent=2).encode())
    for file,data in changes.items():atomic(file,data)
print('H11',step,name,len(info),'files','dry-run' if args.dry_run else 'installed')
