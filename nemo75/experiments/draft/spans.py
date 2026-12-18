import os,json
from pathlib import Path
import numpy as np
from collections import Counter
import sys
def summary(tag):
    events=json.load(open(os.path.expanduser('~/.local/state/nemo75/prof/'+tag+'.json')))
    events.sort(key=lambda t:t[2])
    by_kernel={}
    for name,d,a,b in events:
        k=name.split('(')[0].split('void ')[-1]
        by_kernel.setdefault((k,d),[]).append((a,b))
    # One merge per layer, on the owner. Exclude MTP by using the window's
    # input as the lower bound. Attribute idle time after the last shared W2.
    start=by_kernel['verify75::input_window',0]
    rows=[]
    for i,(l,r) in enumerate(start):
        end=start[i+1][0] if i+1<len(start) else 1e40
        ex=[]
        for d in (0,1):
            ex.append([(a,b) for a,b in by_kernel['verify75::stage<16>',d] if l<a<end][:28])
        items=sorted((a,b,d) for d in (0,1) for a,b in by_kernel['merge',d] if l<a<end)[:28]
        assert len(items)==28
        # First of two 4096 projections may be MQA out. W2 always last.
        w2=sorted((b,d) for (k,d),ev in by_kernel.items() if k.startswith('verify75::matw') and '4096, false' in k for a,b in ev if l<a<end)
        row=[]
        for j,(a,b,d) in enumerate(items):
            tail=max(t for t,x in w2 if t<=a and x==d)
            row.append([a-tail,max(ex[0][j][1]-ex[0][j][0],ex[1][j][1]-ex[1][j][0])])
        rows.append(row)
    data=np.array(rows)
    print(tag,len(rows),data.mean(0).sum(0).round(),data.mean(0)[:,0].round().astype(int).tolist())
    print('staging',data.mean(0)[:,1].round().astype(int).tolist())
    return data.mean(0)
if __name__=='__main__':
    for t in sys.argv[1:]:summary(t)
