"""Exploratory layer-by-layer route choice. No mixed graph was run."""
from aggregate import A,load,save
from collections import defaultdict
from statistics import mean
import math
def main():
    prof=load(A/'data/layers.csv')
    totals=load(A/'summary/profile_us.csv')
    assert len(prof)==5840
    data=defaultdict(dict)
    for r in prof:
        key=(int(r['k']),r['graph'],int(r['layer']),int(r['window']))
        assert r['gpu'] not in data[key] and r['gpu'] in ('3','4')
        data[key][r['gpu']]=float(r['span'])
    assert all(len(group)==2 for group in data.values())
    result=[];summary=[]
    for k,n in [(64,21),(128,17),(256,20),(512,15)]:
        for name,f in [('mean',mean),('max',max)]:
            def at(g,l):
                return mean(f(data[k,g,l,w].values()) for w in range(n))
            pairs={pair:[at(pair[1],l)-at(pair[0],l) for l in range(10)] for pair in ['SB','sb']}
            upper,lower=pairs.values()
            avg=[(a+b)/2 for a,b in zip(upper,lower)]
            if name=='mean':
                [v]=[r for r in totals if r['session']=='A' and r['k']==str(k) and r['metric']=='span']
                assert math.isclose(sum(avg),float(v['delta']),abs_tol=1e-8)
            for i,(a,b,c) in enumerate(zip(upper,lower,avg),1):
                result.append(dict(k=k,aggregation=name,ordinal=i,delta_SB_us=a,delta_sb_us=b,mean_delta_us=c,
                                   agree_on_local=a<0 and b<0,agree_on_split=a>=0 and b>=0))
            for train,test in [('SB','sb'),('sb','SB')]:
                chosen=[i for i,x in enumerate(pairs[train]) if x<0]
                row=dict(k=k,aggregation=name,train=train,test=test,local_positions=' '.join(str(i+1) for i in chosen) or '-',
                         local_count=len(chosen),switches=sum((a<0)!=(b<0) for a,b in zip(upper,lower)),
                         agree_local=sum(a<0 and b<0 for a,b in zip(upper,lower)),
                         calibrated_delta_us=sum(pairs[train][i] for i in chosen),
                         heldout_delta_us=sum(pairs[test][i] for i in chosen),
                         all_local_heldout_delta_us=sum(pairs[test]),mean_min_layer_us=min(avg),mean_max_layer_us=max(avg))
                summary.append(row)
                print(k,name,train,row['local_positions'],row['switches'],row['agree_local'],*[round(q,3) for q in list(row.values())[-5:]])
    save('layer_choice',result)
    save('layer_transfer',summary)
if __name__=='__main__':main()
