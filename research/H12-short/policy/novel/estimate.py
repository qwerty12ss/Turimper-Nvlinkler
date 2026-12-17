from pathlib import Path
import numpy as np,sys,json,csv
HERE=Path(__file__).parent.resolve()
sys.path.insert(0,str(HERE.parent))
from screen import Task,TRACE
def stats(task):
    r=task.raw; stream=[];tally={}; latest=[{} for _ in range(13)]
    chosen,=TRACE.glob(task.name+'-*')
    maps=[np.memmap(chosen/f'map{i}.i32',dtype='i4',mode='r').reshape(-1,24576) for i in [0,1]]
    assert len(maps[0])==len(maps[1])==(len(r)+31)//32
    # Rank-local shortlist at previous checkpoint. Conservative descriptive proxy only.
    def add(key,test=True):
        tally[key]=tally.get(key,0)+int(test)
    def learn(tok):
        for length in range(1,min(12,len(stream))+1):
            key=tuple(stream[-length:])
            latest[length][key]=tok
        stream.append(tok)
    for i in np.flatnonzero(task.train):
        ids=r[i,:112].reshape(7,16)
        n=int(r[i,2168]); stop=n-1;out=r[i,2160:2160+n]
        inp=r[i,2152]
        if not len(stream):learn(inp)
        assert stream[-1]==inp
        if stop<7:
            add('fail')
            tok=int(out[-1])
            if tok not in ids[stop]:
                add('outside')
                add(f'depth{stop}')
                other=ids[np.arange(7)!=stop]
                add('elsewhere',tok in other)
                add('earlier',tok in ids[:stop]);add('later',tok in ids[stop+1:])
                add('near_prev',stop>0 and tok in ids[stop-1]);add('near_next',stop<6 and tok in ids[stop+1])
                for limit in [1,2,4,8]:
                    add(f'earlier_top{limit}',tok in ids[:stop,:limit])
                    add(f'later_top{limit}',tok in ids[stop+1:,:limit])
                    add(f'any_top{limit}',tok in other[:,:limit])
                rank=tok//124160;local=tok%124160
                seen=local in maps[rank][i//32]
                following=local in maps[rank][min(len(maps[rank])-1,i//32+1)]
                add('map_prev',seen);add('map_both',seen and following)
                add('map_exact',i%32==0)
                add('map_exact_present',i%32==0 and seen)
                prev=stream+list(out[:-1])
                for dist in [8,32,128,512,8192]:
                    add(f'recent{dist}',tok in prev[-dist:])
                longest={}
                for length in range(1,min(12,len(prev))+1):
                    prediction=latest[length].get(tuple(prev[-length:]),-1)
                    if prediction>=0:longest[length]=prediction
                evens=[k for k in longest if k%2==0 and k<=8]
                odds=[k for k in longest if k%2!=0]
                full=list(longest)
                even_hit=bool(evens) and longest[max(evens)]==tok
                odd_hit=bool(odds) and longest[max(odds)]==tok
                add('even2to8',even_hit)
                add('odd1to11',odd_hit)
                add('odd_extra',odd_hit and not even_hit)
                add('all1to12',bool(full) and longest[max(full)]==tok)
                add('single_extra',longest.get(1)==tok and not even_hit)
                add('longer_extra',any(k>8 and v==tok for k,v in longest.items()) and not even_hit)
                add('last_unseen',bool(set(ids[:stop].flatten())-set(out[:-1])) and tok in set(ids[:stop].flatten())-set(out[:-1]))
        for z in out:learn(z)
    return dict(task=task.name,**tally)
rows=[stats(Task(name)) for name in ('seo','scene')]
with open(HERE/'opportunities.csv','w') as f:
    fields=list(dict.fromkeys(k for row in rows for k in row))
    w=csv.DictWriter(f,fieldnames=fields,restval=0);w.writeheader();w.writerows(rows)
for r in rows:print(r)
