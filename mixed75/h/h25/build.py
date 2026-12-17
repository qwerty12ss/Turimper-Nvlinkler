from pathlib import Path
import shutil,subprocess,os,tempfile
D=Path(__file__).resolve().parent
P=Path(os.environ['P']); A=P/'tp2-H19-draft-1216'; B=P/'tp2-prefill20-1216'; W=P/'tp2-window20-nv-1216'; V=P/'tp2-window-1216'
Y=Path(os.environ['Y'])
assert all((p/'STOP').exists() for p in (A,B,W,V))
shutil.copytree(A,Y,symlinks=True,ignore=shutil.ignore_patterns('state','__pycache__','*.log','*.jsonl','*.pstats'))
(Y/'state').mkdir(); shutil.copyfile(A/'state/env.json',Y/'state/env.json')
def overlay(root,names):
 for n in names.split():
  assert not (Y/n).is_symlink()
  shutil.copyfile(root/n,Y/n)
def change(n,a,b):
 p=Y/n;assert not p.is_symlink()
 s=p.read_text();assert s.count(a)==1,(n,a)
 s=s.replace(a,b);compile(s,n,'exec');p.write_text(s)
overlay(W,'batch19.py conv19.py delta19.so dense19.so hc.so hc19.py hcpack.so join.so libbatch19.so mat18.so nv20.py qsa19.so window18.json window18.py hcfast.py h11qsa.py mixwrap.py gdn_conv.py .build/site/vllm/model_executor/models/qwen2_moe.py')
moe='.build/site/vllm/model_executor/layers/fused_moe/'
overlay(W,moe+'runner/shared_experts.py '+moe+'runner/moe_runner.py')
change(moe+'runner/moe_runner.py','            else:\n                result = shared_output + fused_output','            elif shared_output.shape[0]==4608:\n                import pp20\n                result = pp20.jadd(shared_output,fused_output)\n            else:\n                result = shared_output + fused_output')
subprocess.run(['git','merge-file',Y/'wide.py',V/'wide.py',W/'wide.py'],check=True)
overlay(B,'act20.py blas20.py d3live.so extras.py h2live.so half20.so hc20.py hcn20.py lt20.so mirror.so mix.so n20.py policy20.py pp17.py pp17_index.so pp17_scan.so pp20.py short1280.so short1792.so short20.py short2048.so warm20.py watch20.py zero.so active14.py gdn14.py mixed.py repeat75.py .build/site/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py '+moe+'experts/fused_humming_moe.py')
for s in ('policy20','short20'):
 change(s+'.py',f"getattr(engine,'{s}',False)",f"getattr(engine,'_{s}_enabled',False)")
 change(s+'.py',f'engine.{s}=True',f'engine._{s}_enabled=True')
overlay(D.parent/'H19-draft/src','candidate.so path.npy all_0_3.npy')
change('d7.py',f"dir17=Path('{D.parent}/H19-draft/src')",'dir17=root')
change('serve.py','state, 18769,','state, 18825,')
raw=Path(tempfile.mkdtemp(dir='/dev/shm',prefix='tp225.'))
for p,v in [(D/'trace-path',raw),(Y/'trace14dir',raw),(Y/'runtime',Y/'.build')]:p.write_text(str(v)+'\n')
