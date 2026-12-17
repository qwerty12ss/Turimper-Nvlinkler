"""Recompute the evidence tables offline with Python 3. No GPU or model necessary."""
import hashlib, subprocess, csv, statistics as st, math, sys, random
from pathlib import Path
assert __debug__, 'Do not run with -O'
root=Path(__file__).resolve().parent
def read(name):
    with open(root/(name+'.csv')) as f:return list(csv.DictReader(f))
def md(x):return st.median(list(x))
def match(x,y):return math.isclose(x,y,rel_tol=1e-8,abs_tol=1e-8)
def pct(x,y):return 100*(1-y/x)
def output(file,rows):
    import io
    buf=io.StringIO()
    w=csv.writer(buf,lineterminator='\n')
    for row in rows:w.writerow([format(v,'.9f') if isinstance(v,float) else v for v in row])
    if '--emit' in sys.argv:(root/file).write_text(buf.getvalue())
    else:assert buf.getvalue()==(root/file).read_text(),file
    print(buf.getvalue(),end='')
if (root/'SHA256SUMS').exists() and '--emit' not in sys.argv:
    for s in (root/'SHA256SUMS').read_text().splitlines():
        digest,name=s.split('  ',1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
for p in root.rglob('*.py'):
    compile(p.read_bytes(),str(p),'exec')
assert (root/'final.log').read_text().strip().endswith('PASS')
assert 'PASS 792 GDN calls' in (root/'combined.log').read_text()
assert 'ERR_NVCMPGPU' in (root/'ref.ncu.csv').read_text()
assert 'CMP_DEVICE_NOT_SUPPORTED' in (root/'breakdown.log').read_text()
sass=read('sass')
ss={r['sha256'] for r in sass if r['file']=='stages.so'}
for f,num in [('qsa14_01.so',9),('pp17_index.so',13)]:
    group=[r for r in sass if r['file']==f]
    assert len(group)==num and all(r['sha256'] in ss for r in group)
assert sum(r['sha256'].startswith('075c2306d525') for r in sass)==2
idx=read('index_final')
assert len(idx)==220 and sum(int(r['valid']) for r in idx)==33867567360
assert sum(int(r['rows']) for r in idx)*512==259522560
for r,(step,rank) in zip(idx,((i,j) for i in range(4,114) for j in (0,1))):
    cut=2304 if step<15 else 2368
    assert (int(r['step']),int(r['rank']),int(r['rows']),int(r['width']))==(step,rank,[cut,4608-cut][rank],step*1152)
    assert int(r['compact'])==(step>=43)
    for name,prefix in [('H17','a'),('C4','b')]:
        assert match(float(r[name]),md(float(r[prefix+str(j)]) for j in range(7)))
def index_time(n,key):
    return sum(max(float(r[key]) for r in idx if int(r['step'])==j) for j in range(4,n+1))*.01
scan=read('scan_final')
assert len(scan)==74
g0,g1=[[float(r['ms']) for r in scan if r['method']==m] for m in '01']
assert len(g0)==len(g1)==37
def bootstrap(x,y):
    rand=random.Random(8261)
    per=[100*(1-b/a) for a,b in zip(x,y)]
    stats=sorted(md(rand.choices(per,k=len(per))) for _ in range(4000))
    return [md(per),stats[100],stats[3899]]
print('GDN median ms, time saved %, paired median % and empirical bootstrap interval',md(g0),md(g1),pct(md(g0),md(g1)),bootstrap(g0,g1))
prior=read('prior_kernels')
base=read('baseline')
comb=read('combined')
stage=read('stages')
assert len(stage)==11840 and len(comb)==204
result=[['k','cold_H17_s','tps_H17','goal_s','need_s','gdn_prior_s','gdn_save_s_if_same_fraction','idx_H17_cmp_s','idx_C4_cmp_s','idx_cut_pct','scale_required','scale_gdn','model_speed_pct','model_0.6_pct','model_0.8_pct','model_1.0_pct']]
dual=[['k','step','baseline_ms','B8_ms','C4_ms','both_ms','time_cut_pct','paired_pct','lo_pct','hi_pct']]
timing=[['step','mode','stage','p50_us']]
for k,n in [(128,28),(256,56),(512,113)]:
    ref=[r for r in base if int(r['k'])==k]
    assert [float(r['engine_cached'])>0 for r in ref]==[False,True,True]
    assert all(int(r['local_count'])==k*1024 and int(r['image_tokens'])==1024 and r['answer_ok']==r['stopped']==r['cache_safe']=='True' for r in ref)
    t=float(ref[0]['prefill_s'])
    g=[float(r['summed_kernel_ms'])/1000 for r in prior if r['tag']==f'links14cold{k}-000-fox-10' and 'gdn_forward' in r['symbol'] and int(r['calls'])==n*30]
    assert len(g)==2
    g=st.mean(g);s=g*(1-md(g1)/md(g0));a,b=index_time(n,'H17'),index_time(n,'C4')
    scale=g/(n*30*md(g0)/1000)
    def model(alpha):return 100*(t/(t-s-alpha*(a-b))-1)
    result.append([k,t,k*1024/t,t/1.07,t*7/107,g,s,a,b,pct(a,b),(t*7/107-s)/(a-b),scale,*map(model,[scale,.6,.8,1.])])
    x=[[float(r['ms']) for r in comb if int(r['mode'])==m and int(r['step'])==n] for m in range(4)]
    assert all(len(z)==17 for z in x)
    dual.append([k,n,*map(md,x),pct(md(x[0]),md(x[3])),*bootstrap(x[0],x[3])])
    for m in range(2):
        part=[r for r in stage if int(r['step'])==n and int(r['candidate'])==m]
        for op in dict.fromkeys(r['op'] for r in part):
            vals=[float(r['us']) for r in part if r['op']==op]
            assert len(vals)==320
            timing.append([n,m,op,md(vals)])
output('projection.csv',result)
output('local.csv',dual)
output('stage_median.csv',timing)
assert (root/'stress.log').read_text().strip().endswith('PASS')
assert (root/'repeat/final.log').read_text().strip().endswith('PASS')
assert (root/'repeat/stress.log').read_text().strip().endswith('PASS')
assert 'PASS 792 GDN calls' in (root/'repeat/combined.log').read_text()
assert len(read('repeat/index_final'))==220
assert all(r['sha256']==r['rebuilt_sha256'] for r in read('repeat/code'))
if (root/'tp2_summary.csv').is_file():
    subprocess.run([sys.executable,'-B',str(root/'tp2_summary.py')],check=True)
    subprocess.run([sys.executable,'-B',str(root/'tp2_warm.py')],check=True)
    solo=read('tp2_ablation')
    assert [r['mode'] for r in solo]==list('3210')
    assert all(r['same_ids']==r['same_text']==r['answer_ok']==r['stopped']=='True' and not int(r['cached']) for r in solo)
    cross=read('tp2_crosscheck')
    assert len(cross)==12
    assert all(r['common']==r['same_bits']==r['positions']==r['n']==r['m'] and not float(r['max']) and not int(r['bad_argmax']) for r in cross)
    cold=[r for r in read('hardware/tp2') if r['cached']=='0' and r['phase']=='prefill']
    assert len(cold)==12
    print('Hardware intervals passing coverage and sync checks',sum(r['usable']=='True' for r in cold),'of',len(cold))
    print('PASS offline, CMP and TP2')
else:
    print('PASS offline, CMP only')
