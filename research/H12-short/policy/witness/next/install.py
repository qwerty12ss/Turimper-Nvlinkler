"""Install H12 policy in a STOPped TP2 experimental copy only.
Run by the server owner. Never patches an active engine, launch profile, router or H11K."""
from pathlib import Path
import tempfile,hashlib,os,argparse,json,re
here=Path(__file__).parent.resolve()
perf=here.parents[3]/'qwen4-35b-sm75-tp2-20261204/performance'
arg=argparse.ArgumentParser()
arg.add_argument('engine',type=Path)
arg.add_argument('--undo',action='store_true')
arg.add_argument('--dry-run',action='store_true')
a=arg.parse_args()
e=a.engine.resolve()
assert e.parent==perf and re.fullmatch(r'tp2-H12-[\w-]*engine-[0-9]+',e.name),e
assert e.is_dir() and (e/'STOP').is_file() and e.stat().st_uid==os.getuid()
sha=lambda x:hashlib.sha256(x).hexdigest()
def put(f,b):
    assert f.parent==e and not f.is_symlink() and f.resolve()==f
    with tempfile.NamedTemporaryFile(dir=e,delete=False) as t:
        t.write(b)
        temp=Path(t.name)
    temp.chmod(0o600)
    temp.replace(f)
d=e/'d7.py'
so=e/'tree7.so'
choice=e/'policy12'
flags=e/'option13'
backup=e/'d7.py.before12'
legacy=e/'tree7.so.before12'
manifest=e/'.policy12'
for f in (d,so,choice,flags,backup,legacy,manifest):assert f.resolve()==f and not f.is_symlink()
if a.undo:
    info=json.loads(manifest.read_text())
    assert sha(d.read_bytes())==info['d7'] and sha(so.read_bytes())==info['tree']
    if not a.dry_run:
        backup.replace(d);legacy.replace(so);choice.unlink();flags.unlink();manifest.unlink()
    print('H12 policy undo ok')
    exit()
assert sha(so.read_bytes())=='60367c246c1b851169633609cb95c4bd7fb21f1b057ee869b267b7992335c228'
assert sha((e/'draft_fit.bin').read_bytes())=='89dc8bfe0aef4b19fbdeb6ee80ad09aaa1779cfd5e73f8a33f79b4ef75be2fb9'
assert all(not f.exists() for f in (choice,flags,backup,legacy,manifest))
for line in (here/'gpu.sha256').read_text().splitlines():
    digest,f=line.split()
    assert Path(f).name==f and sha((here/f).read_bytes())==digest,f
old=d.read_text()
assert old.count('def setup10():')==1 and old.count('    setup10()')==1
old=old.replace('def setup10():','def setup10(req):').replace('    setup10()','    setup10(req)')
anchor="    if rc:raise RuntimeError(('draft.config',rc))"
assert old.count(anchor)==1
text=old.replace(anchor,anchor+'''
    # Single request, immediately before graph replays. Agreement is checked on CPU.
    arm12=0;mode13=0;prefill19=None
    if stage10==3 and not probe10 and updating:
        from vllm.distributed.parallel_state import get_tp_group
        try:
            arm12=int((root/'policy12').read_text().strip())
            mode13=int((root/'option13').read_text().strip())
        except (OSError,ValueError):arm12=-1
        # Never log or persist the prefill tail. Both TP ranks must use the same local inputs.
        import hashlib
        check19=bytes(32)
        if 48<=arm12<=63:
            try:
                prefill19=np.ascontiguousarray(req.prefill_token_ids[-512:],dtype=np.int32)
                if prefill19.ndim!=1:raise ValueError('bad prefill vector')
                check19=hashlib.sha256(prefill19.tobytes()).digest()
            except (TypeError,AttributeError,OverflowError,ValueError):
                arm12=-1
        vote=torch.tensor([arm12 if 0<=arm12<=63 else -1,mode13 if 0<=mode13<=7 else -1,*check19],dtype=torch.int32,device='cpu')
        votes=[torch.empty_like(vote) for _ in range(2)]
        torch.distributed.all_gather(votes,vote,group=get_tp_group().cpu_group)
        if not (torch.equal(votes[0],votes[1]) and 0<=arm12<=63 and 0<=mode13<=7):
            raise RuntimeError('H12 inconsistent policy switch')
    tree.config12.argtypes=[C.c_int]
    e12=tree.config12(arm12)
    if e12:raise RuntimeError(('H12 config12',e12))
    tree.config13.argtypes=[C.c_int]
    e13=tree.config13(mode13)
    if e13:raise RuntimeError(('H12 config13',e13))
    if arm12>=48:
        tree.prefill_policy19.argtypes=[P,C.c_int,C.c_int,P]
        r19=tree.prefill_policy19(prefill19.ctypes.data,len(prefill19),arm12,torch.cuda.current_stream().cuda_stream)
        if r19:raise RuntimeError(('H12 input',r19))
        print('H12 prefix history',arm12,'rank',rank_base//124160,'count',len(prefill19),flush=True)
    if updating:print('H12 tree',arm12,'rank',rank_base//124160,'option13',mode13,flush=True)
''')
# The runtime enumerates d7.variants before entering each DFlash CUDA capture.
# A reset inside the captured graph would wrongly run on every replay.
assert text.count("variants='RP'")==1
assert text.count('rc=tree.reset_policy(torch.cuda.current_stream().cuda_stream)')==1
runtime=Path((e/'runtime').read_text().strip())/'site/vllm/v1/worker/gpu/cudagraph_utils.py'
assert 'd7.variants if drafter' in runtime.read_text()
text=text.replace("variants='RP'", """
class _CaptureVariants16(str):
    def __iter__(self):
        for arm in super().__iter__():
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('H12 pre-capture reset inside capture')
            err=tree.reset_policy(torch.cuda.current_stream().cuda_stream)
            if err:raise RuntimeError(('H12 reset before graph',err))
            yield arm
variants=_CaptureVariants16('RP')
""")
compile(text,str(d),'exec')
new=(here/'tree19.so').read_bytes()
if not a.dry_run:
    put(backup,d.read_bytes());put(legacy,so.read_bytes())
    put(so,new);put(d,text.encode());put(choice,b'0\n');put(flags,b'0\n')
    put(manifest,json.dumps(dict(d7=sha(d.read_bytes()),tree=sha(so.read_bytes()))).encode())
print('H12 policy ready',e.name,sha(new)[:16], 'dry' if a.dry_run else 'installed')
