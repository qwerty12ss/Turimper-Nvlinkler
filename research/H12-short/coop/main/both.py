from pathlib import Path
import os,subprocess,re,sys,hashlib
d=Path(__file__).parent.resolve()
dst=Path(sys.argv[1]).resolve();ek=Path(os.environ['ek'])
assert re.fullmatch('tp2-H12-round[0-9]+-engine-1216',dst.name) and dst.parent==ek.parent and (dst/'STOP').exists() 
records={}
for p in [d.parent,d]:
    import csv,json
    raw=list(csv.DictReader((p/'confirm.csv').open()))
    def score(i):
        v=[r for r in raw if int(r['u'])==i]
        if {(int(r['rank']),int(r['seq'])) for r in v} != {(k,j) for k in (0,1) for j in (131072,262144,524288)}:return -1
        if not all(int(r['n'])==29 and int(r['wins'])>=24 for r in v):return -1
        return min(float(r['gain']) for r in v)
    u=max(json.loads((p/'keep.json').read_text()),key=score)
    assert score(u)>5
    records[p]=u
    print('COOP',p.name,u,score(u))
f=dst/'coop75.py'
s=f.read_text()
assert f.resolve()==f and f.stat().st_nlink==1 and (dst/'coop12.so').read_bytes()==(d.parent/'new.so').read_bytes()
assert f"H12 coop {records[d.parent]}" in s
assert s.count('if k.shape[1]==576 and out.shape[0]==16')==1
s=s.replace('checked=False',"""new12b=ct.CDLL(str(Path(__file__).with_name("coop12b.so"))).run
new12b.argtypes=new12.argtypes
new12b.restype=ct.c_int
checked=False""")
s=s.replace('    if k.shape[1]==576 and out.shape[0]==16',f'''    if k.shape[1]==2304 and out.shape[0]==16 and k.stride(1)%16==0 and k.stride(0)%16==0 and not k.data_ptr()%16 and not v.data_ptr()%16:
        if not checked:
            print("H12 coop main {records[d]}",k.stride(),flush=True)
            checked=True
        code=new12b(ct.byref(args),16,{records[d]},torch.cuda.current_stream().cuda_stream)
    elif k.shape[1]==576 and out.shape[0]==16''')
compile(s,str(f),'exec')
assert not (dst/'coop12b.so').exists()
(dst/'coop12b.so').write_bytes((d/'new.so').read_bytes())
f.write_text(s)
