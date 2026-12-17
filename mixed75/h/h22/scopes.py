"""Inter-request transfer on exact agent trajectories. H19's own state remains on."""
from summary import *
def dataset():
    metrics=[];delta=[]
    for arm,project in [('P','bP'),('Full','cFull')]:
        all_traces=collections.defaultdict(list)
        for t in ['real1','code1']:
            suff=t[0]+'WSP_11'
            groups={'H19':validated(t,('bCtrl' if arm=='P' else 'cCtrl')+suff),'project':validated(t,project+suff)}
            for scope in ['single','session']:
                key='m'+arm+scope+suff
                if (D/'results'/f'{key}.jsonl').is_file():
                    groups[scope]=validated(t,key,scope)
            for name,r in groups.items():
                all_traces[name]+=r
                metrics.append(dict(**agg(r,arm,t),scope=name))
            for a,b in [('H19','single'),('single','session'),('session','project'),('single','project'),('H19','project')]:
                if a not in groups or b not in groups:continue
                for x,y in zip(groups[a],groups[b]):
                    delta.append(dict(arm=arm,trace=t,idx=x['idx'],action=x['action'],before=a,after=b,
                        active=y['h22']['source'],tokens=y['generated'],saved=int(x['windows']-y['windows']),
                        saved_ms=1000*(x['decode_s']-y['decode_s'])))
        for key,z in all_traces.items():
            if len(z)!=47:continue
            r=dict(**agg(z,arm,'all'),scope=key)
            metrics.append(r)
            print(arm,key,*[round(r[f],4) for f in ('rate','ms','windows','pct','ttft','wall','outstanding_ms')])
    write('scopes.csv',metrics);write('scopes-delta.csv',delta)
if __name__=='__main__':dataset()
