"""Summarize clean same-session TP2 pairs. The cold pilot and accuracy runs are excluded."""
from pathlib import Path
from statistics import median
import csv, ast, sys, re, io
assert __debug__
root=Path(__file__).resolve().parent
def read(p):
    with (root/p).open() as f:return list(csv.DictReader(f))
rows=read('tp2_times.csv');checks=read('tp2_kl.csv')
def select(kind,k,mode):
    return [r for r in rows if r['tag'].startswith(f'{kind}{k}p{mode}-')]
def pct(a,b):return 100*(a/b-1)
def f(r,k):return float(r[k])
def checkrows(r,k):
    assert f(r,'image_tokens')==1024 and f(r,'local_count')==1024*k
    assert all(r[key]=='True' for key in ('same_ids','same_text','answer_ok','stopped','cache_safe'))
    assert not f(r,'mismatch') and not f(r,'preemptions')
    assert f(r,'prefix_queries')==k*1024 and f(r,'prefix_hits')==f(r,'cached')
def save(p,records):
    buf=io.StringIO()
    out=csv.DictWriter(buf,fieldnames=list(records[0]),lineterminator='\n');out.writeheader()
    out.writerows(records)
    if '--emit' in sys.argv:(root/p).write_text(buf.getvalue())
    else:assert buf.getvalue()==(root/p).read_text()
result=[];total0=total1=0
for k in (128,256,512):
    a,b=[select('clean',k,i) for i in [0,3]]
    if '--partial' in sys.argv and min(len(a),len(b))<3:continue
    assert len(a)==len(b)==3
    for series in (a,b):
        for r in series:checkrows(r,k)
        assert not f(series[0],'cached') and f(series[1],'cached')==f(series[2],'cached')>0
    assert f(a[1],'cached')==f(b[1],'cached')
    ta,tb=f(a[0],'prefill_s'),f(b[0],'prefill_s')
    total0+=ta;total1+=tb
    x=dict(k=k,tokens=k*1024,H17_s=ta,PP_s=tb,H17_tps=1024*k/ta,PP_tps=1024*k/tb,
           gain_pct=pct(ta,tb),cut_s=ta-tb,goal_s=ta/1.07,margin_s=ta/1.07-tb,cached=int(f(a[1],'cached')))
    for col in ['ttft_s','visible_s','wall_s','decode_tps','accepted_pct','window_ms','windows','generated']:
        for name,series in [('H17',a),('PP',b)]:
            x[name+'_cold_'+col]=f(series[0],col)
            x[name+'_warm_'+col]=median(f(v,col) for v in series[1:])
    result.append(x)
    print(k,'cold',round(ta,4),round(tb,4),'speed %',round(pct(ta,tb),3),'warm TTFT',x['H17_warm_ttft_s'],x['PP_warm_ttft_s'])
    if '--partial' in sys.argv:continue
    for mode in [0,3]:
        pair=select('bits',k,mode)
        assert len(pair)==2
        for i,r in enumerate(pair):
            checkrows(r,k)
            routes=ast.literal_eval(r['routes'])
            assert sorted(int(g[0]) for g in routes)==[0,1]
            for rank,flag,scan,dense,compact in routes:
                assert int(flag)==mode
                if i or not mode:assert not any(map(int,(scan,dense,compact)))
                else:
                    assert int(scan)==30*(k*1024//4608)
                    assert int(dense)>0 and (int(compact)>0)==(k>=256)
    for i in range(2):
        check,=[r for r in checks if r['ref']==select('bits',k,0)[i]['tag'] and r['variant']==select('bits',k,3)[i]['tag']]
        assert all(int(check[c])==int(a[i]['generated']) for c in ('n','m','common','positions','same_bits'))
        assert all(f(check,c)==0 for c in ('bad_argmax','changed_ids','changed_logits','max_abs','max','mean','p95'))
if '--partial' not in sys.argv:
    assert len(checks)==6 and len(rows)==32
    print('Total',total0,total1,pct(total0,total1),'vocab positions',sum(int(r['positions']) for r in checks))
    save('tp2_summary.csv',result)
