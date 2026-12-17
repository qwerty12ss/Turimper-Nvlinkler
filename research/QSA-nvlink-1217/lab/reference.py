"""Check historical H15 V warm requests separately. They don't enter the A/B contrast."""
from aggregate import A,load,save
from pathlib import Path
import math,csv,hashlib,sys,subprocess,json,io
commit='a57151d3a97f3446ce76044ba67c920283ace2d8'
path='mixed75/h/h15/data/requests.csv'
cfg='k task phase graph prompt image generated reasoning_tokens cached enabled hit quick repair accepted proposed windows finish'.split()
hashkeys='input_sha256 request_sha256 image_sha256 answer_sha256'.split()
times='wall_s decode_s ttft_s visible_stream prefill_s'.split()
def extract():
    repo=A.parents[1]/'qwen4-fp8-sm75-tp2'
    src=subprocess.check_output(['git','-C',str(repo),'show',commit+':'+path])
    published=list(csv.DictReader(io.StringIO(src.decode())))
    hist=[]
    for r in published:
        if r['engine']!='H15' or r['phase']!='warm':continue
        k,t=r['k'],r['task']
        assert r['graph']=='V'
        base=A.parent/'H15-audit/results'/f'H15-{k}-{t}-warm'
        now=A/'private/long'/f'V-{k}-{t}-warm'
        def j(p,f):return json.loads((p/f).read_text())
        x,y=[j(d,'row.json') for d in (base,now)]
        for col in times:assert float(r[col])==x[col]
        for col in cfg+['policy','draft','clean','gdn','hc','arm','tail']:
            assert x[col]==y[col],(k,t,col)
        a,b=[j(d,t+'.json') for d in (base,now)]
        assert all(a[n]==b[n] for n in hashkeys+['request_limit','effort','context','available_at_start'])
        ids=j(base,'ids.json')
        assert ids==j(now,'ids.json') and (base/(t+'.txt')).read_bytes()==(now/(t+'.txt')).read_bytes()
        hist.append(dict(commit=commit,published_sha256=hashlib.sha256(src).hexdigest(),
                    **{n:r[n] for n in cfg+times},**{n:a[n] for n in hashkeys},
                    ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest()))
    assert len(hist)==6
    with (A/'data/archived-h15.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=hist[0],lineterminator='\n');w.writeheader();w.writerows(hist)
def main():
    if '--extract' in sys.argv:extract()
    orig=load(A/'data/archived-h15.csv')
    live=[r for r in load(A/'data/six.csv') if r['graph']=='V' and r['phase']=='warm']
    assert len(orig)==len(live)==6
    rows=[]
    for x in orig:
        [y]=[r for r in live if (r['k'],r['task'])==(x['k'],x['task'])]
        assert x['commit']==commit
        for n in cfg+hashkeys+['ids_sha256']:
            assert x[n]==y[n],(n,x[n],y[n])
    for k,t in [(r['k'],r['task']) for r in orig]+[('all','all')]:
        def total(batch,name):
            subset=[r for r in batch if k=='all' or (r['k'],r['task'])==(k,t)]
            secs=math.fsum(float(r['decode_s']) for r in subset)
            if name=='decode_tps':return sum(int(r['generated'])-1 for r in subset)/secs
            if name=='window_ms':return secs*1000/sum(float(r['windows']) for r in subset)
            return math.fsum(float(r[name]) for r in subset)
        for m in times+['decode_tps','window_ms']:
            a,b=total(orig,m),total(live,m)
            rows.append(dict(k=k,job=t,metric=m,historical_V=a,session_A_V=b,delta=b-a,pct=100*(b-a)/a))
            if k=='all' or m=='wall_s': print(k,t,m,*[round(z,5) for z in [a,b,b-a,100*(b-a)/a]])
    save('reference',rows)
if __name__=='__main__':main()
