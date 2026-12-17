"""Install the mirrored experiment into the stopped private, already prepared H19 copy only."""
from pathlib import Path
import ast,shutil
r=Path(__file__).resolve().parents[1]
dst=r.parent/'qwen4-35b-sm75-tp2-20261204/performance/tp2-qexact-1216'
assert (dst/'STOP').is_file() and (dst/'exact_adapter.py').read_bytes()==(r/'lab/exact_adapter.py').read_bytes()
assert (r/'build/b5.so').is_file()
def edit(name,changes):
 p=dst/name
 assert p.stat().st_nlink==1 and p.resolve().is_relative_to(dst.resolve())
 s=p.read_text()
 for a,b in changes:
  assert s.count(a)==1,(name,a)
  s=s.replace(a,b)
 ast.parse(s);p.write_text(s)
edit('.build/site/vllm/v1/worker/gpu/cudagraph_utils.py',[("'ABSbsUV' if multi","'AbsBSUV' if multi")])
edit('graph14.py',[('    if key in ("U","V"):\n        import inject\n        inject.start()\n','')])
edit('h11qsa.py',[('        import inject\n        inject.save(window18,q,k,t,v,z,r,keys,pos,tree)\n','')])
edit('exact_adapter.py',[
 ("_ready=None\ndef prepare", """b5=C.CDLL(str(Path(__file__).with_name('b5.so')))
b5.select5.argtypes=[P]*4+[I]*3+[P];b5.select5.restype=I
_ready=None
def prepare"""),
 ("or window18.arm not in ('b','s'):return False","or window18.arm not in ('b','s','U','V'):return False"),
 (' cleared=_ready is not None',""" if window18.arm in ('U','V'):
  import h11qsa
  h11qsa.issue(h11qsa.q19,q,k,t,v,z,*wide.last_keys,wide.tree,z.shape[1],q.stride(0),q.stride(1),k.stride(0),576,r,0,2)
  check=b5.select5(z.data_ptr(),v.data_ptr(),o.data_ptr(),w.data_ptr(),z.shape[1],r,12,st)
  if check:raise RuntimeError(('local histograms',check))
  window18.count['local512']+=1
  _ready=None
  return
 cleared=_ready is not None""")])
shutil.copy2(r/'build/b5.so',dst/'b5.so')
