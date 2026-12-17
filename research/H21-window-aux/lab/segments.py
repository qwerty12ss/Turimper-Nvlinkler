from ends import *
import tempfile
cases={'H18':(0,False,0),'MS':(0,False,3),'B36':(0,True,0),'B112':(2,True,0),'B256':(6,True,0),'B256MS':(6,True,3)}
def positions(n):return {'first':0,'middle':n//2-8,'last':n-16}
folder=Path((F/'root').read_text().strip())
def make():
 records=[]
 for k in (128,256,512):
    seq=np.load(C.PERF/f'tp2-sm75-1213/T{k}/routes.npy').astype('i4')
    for count,both in [(0,False),(0,True),(2,True),(6,True)]:
        extra=setall(count,both); m=C.seed(); indexes=positions(len(seq))
        miss=[];maps=[];ws={}
        for i,step in enumerate(seq):
            if i in indexes.values():ws[i]=m.copy()
            a,y=C.step(m,step);miss.append(a);maps.append(y)
            if i-15 in indexes.values():
                label=next(u for u,t in indexes.items() if t==i-15)
                mp=np.array(maps[-16:]);assert mp.min()>=0
                sub=np.array(miss[-16:]);z=dict(x=seq[i-15:i+1],initial=ws[i-15],after=m,logical=mp,miss=sub)
                np.savez(folder/f'{k}-{label}-{extra}.npz',**z)
                records.append(dict(k=k,phase=label,extra=extra,first=i-15,miss=int(sub.sum())))
        print(k,extra,np.array(miss).sum(),flush=True)
 with open(F/'data/segments.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
if __name__=='__main__':make()
