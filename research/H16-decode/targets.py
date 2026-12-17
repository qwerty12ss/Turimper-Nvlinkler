from intervals import *
h=Path(os.environ['h'])
baseline=[s for s in csv.DictReader(open(h/'h15/data/requests.csv')) if s['phase']=='warm' and s['engine']=='H15']
def target(s):
    k,t=s['k'],s['task']
    n,w,d,a=float(s['generated'])-1,int(float(s['windows'])),float(s['decode_s']),float(s['accepted'])
    per=d*1000/w
    rate=a/(7*w)
    r=n/w
    gap=r-1-rate*7
    gain=lambda ms:(1.2*r*(ms/per)-r)/7*100
    return dict(k=k,task=t,current=n/d,wanted=1.2*n/d,step=per,accept=rate*100,productive=r,terminal_adjust=gap,window_only=per/1.2,pp_only=gain(per),pp_13_40=gain(13.4),pp_cut1_1=gain(per-1.1),pp_cut0_8=gain(per-.8),rate_cut1_1=100*rate+gain(per-1.1),speed_13_40_plus5=(r+.35)*1000/13.4,ratio_13_40_plus5=(r+.35)*per/r/13.4,ratio_cut1_1_plus6=(r+.42)*per/r/(per-1.1))
if __name__=='__main__':
    tot={q:sum(float(s[q]) for s in baseline) for q in ['windows','decode_s','accepted','generated']}
    tot.update(k='all',task='all',generated=tot['generated']-5)
    results=[target(s) for s in baseline+[tot]]
    tbl=[{k:round(v,5) if isinstance(v,float) else v for k,v in r.items()} for r in results]
    save('targets.csv',tbl)
    for r in tbl:print(r['k'],r['task'],*[r[u] for u in ['current','wanted','window_only','pp_only','pp_13_40','pp_cut1_1','pp_cut0_8','ratio_13_40_plus5','ratio_cut1_1_plus6']])
