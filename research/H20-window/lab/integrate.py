from pathlib import Path
import os,json,shutil
B=Path(os.environ['B']);X=Path(os.environ['X']);W=Path(os.environ['W'])
assert X.name=='tp2-window20-nv-1216' and (X/'STOP').exists() and B.name=='tp2-window-1216'
def write(name,s):
 compile(s,name,'exec')
 assert (X/name).resolve().is_relative_to(X.resolve())
 (X/name).write_text(s)
def patch(f,ops):
 s=(B/f).read_text()
 for a,b in ops:
  assert s.count(a)==1,(f,a)
  s=s.replace(a,b)
 write(f,s)
shutil.copyfile(W/'lab/hc19.py',X/'hc19.py')
for k in ('hc','hcpack'):shutil.copyfile(W/f'hw/{k}.so',X/f'{k}.so')
cfg=json.loads((B/'window18.json').read_text())
cfg['a']=dict(cfg['b'],hc19=True)
(X/'window18.json').write_text(json.dumps(cfg))
patch('hcfast.py',[('def xunpack(w):','''def xunpack(w):
    import hc19
    if hc19.packed:return hc19.decode(w)'''),('    if want_packed==packed:return','''    if want_packed==packed:return
    import hc19,wide
    if (want_packed and getattr(wide,'graph14_key','A') in ('b','s','U','V')) or (not want_packed and hc19.packed):
        return hc19.layout(want_packed)''')])
patch('window18.py',[('def install(model):','''def install(model):
    import hc19
    hc19.setup()'''),('def hc(m,xn):','''def hc(m,xn):
    if spec(arm).get('hc19',False):
        import hc19
        count['hc']+=1
        return hc19.call(m,xn)'''),('    active=wide.graph14_key\n    pack(','''    active=wide.graph14_key
    import hc19
    assert hc19.packed==bool(spec(active).get('hc19',False)),(active,hc19.packed)
    pack(''')])
# V and U used only by the explicit 'dense' run. B/S remain the H18 reference.
cfg['d']=dict(cfg['b'],qkvz='d4',out='d13',qsa='d4',head='d48')
cfg['a']=dict(cfg['d'],hc19=True)
(X/'window18.json').write_text(json.dumps(cfg))
shutil.copyfile(W/'hw/dense.so',X/'dense19.so')
s=(X/'window18.py').read_text()
s=s.replace("def spec(k):","""df=C.CDLL(str(base/'dense19.so')).d19
df.argtypes=[I]+[P]*7+[I,P]
df.restype=I
def spec(k):
    if k in ('U','V'):return cfg['a']""")
s=s.replace("    if run.startswith('s'):","""    if run.startswith('d'):
        assert (n==124160 and j==48) or (n in (5248,6144) and j==4) or (n==2048 and j==13)
        z=torch.empty_like(x) if j==48 else None
        check(df(j,ptr(x),ptr(z),ptr(w),ptr(meta),ptr(side),ptr(head_flags),ptr(y),n,stream))
    elif run.startswith('s'):""")
s=s.replace("    heads[ptr(w)]=(z,meta,side)","""    global head_flags
    head_flags=torch.empty(len(w)//16,dtype=torch.int32,device=w.device)
    shifts=torch.arange(32,device=w.device)
    for i in range(0,len(w),2048):
        v=(meta[i:i+2048].view(-1,16,2,8)!=0).any(3).transpose(1,2).reshape(-1,32)
        head_flags[i//16:i//16+len(v)].copy_((v.long()<<shifts).sum(-1).int())
    heads[ptr(w)]=(z,meta,side)""")
write('window18.py',s)
shutil.copyfile(W/'hw/qsa.so',X/'qsa19.so')
patch('h11qsa.py',[('seen12=set()',"""q19=bind(here/'qsa19.so','run12',8,8)
seen12=set()"""),('        issue(twelve,q,k,t,v,z,keys,pos,tree,z.shape[1],q.stride(0),q.stride(1),k.stride(0),page,r,order,19)',"""        import window18
        move=window18.arm in ('b','s','U','V') and torch.cuda.is_current_stream_capturing()
        if move:window18.count['qsa19']+=1
        issue(q19 if move else twelve,q,k,t,v,z,keys,pos,tree,z.shape[1],q.stride(0),q.stride(1),k.stride(0),page,r,order,2 if move else 19)""")])
shutil.copyfile(W/'hw/gdn.so',X/'delta19.so')
patch('wide.py',[('    global deltalib\n','    global deltalib,delta19\n'),('    print("GDN CUDA SM75 loaded",','''    delta19=ct.CDLL(str(Path(__file__).resolve().with_name('delta19.so')))
    delta19.finish_delta.argtypes=[ct.c_int]+deltalib.finish_delta.argtypes
    delta19.verify_rows.argtypes=deltalib.verify_rows.argtypes
    print("GDN CUDA SM75 loaded",'''),('            check(deltalib.finish_delta(group.data_ptr(),len(group),path.data_ptr(),count.data_ptr(),stream()))','''            if globals().get("graph14_key") in ("b","s"):
                check(delta19.finish_delta(8128,group.data_ptr(),len(group),path.data_ptr(),count.data_ptr(),stream()))
            else:check(deltalib.finish_delta(group.data_ptr(),len(group),path.data_ptr(),count.data_ptr(),stream()))''')])
patch('gdn_conv.py',[('    wide.check(wide.deltalib.verify_rows(initial_state.data_ptr(),wide.prepared_tree.data_ptr(),','''    import window18
    opt=window18.arm in ('b','s','U','V') and torch.cuda.is_current_stream_capturing() and (rows,threads)==(2,256)
    if opt:window18.count["gdn19"]+=1
    wide.check((wide.delta19 if opt else wide.deltalib).verify_rows(initial_state.data_ptr(),wide.prepared_tree.data_ptr(),'''),('terms.data_ptr(),out.data_ptr(),rows,threads,wide.stream()))','terms.data_ptr(),out.data_ptr(),3 if opt else rows,threads,wide.stream()))')])
shutil.copyfile(W/'hw/batch.so',X/'libbatch19.so')
shutil.copyfile(W/'lab/batch.py',X/'batch19.py')
s=(X/'window18.py').read_text().replace('    hc19.setup()','    hc19.setup()\n    import batch19\n    batch19.bind()')
write('window18.py',s)
s=(X/'hcfast.py').read_text().replace('return hc19.layout(want_packed)','import batch19\n        return batch19.transform(want_packed)')
write('hcfast.py',s)
