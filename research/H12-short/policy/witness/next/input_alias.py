from input_cpu import *
def scan():
    train=[task(k) for k in ('seo','scene')]
    ref=policy(40);base=[predict(d,ref) for d in train]
    configs=[]
    for limit in (256,512,1024,2048):
        for odd in (0,1,2):
            for minimum in ((1,2) if odd==2 else (2,)):
                for gain,add,slope,step in ((4,2,0,0),(4,1,0,0),(4,0,0,0),(3,0,.5,.5),(2,-1,1,1),(3,1,.25,.25)):
                    configs.append([limit,odd,1,minimum,7,gain,add,slope,step])
    for gate in (1,2,4,5,6,7):
        for minimum in (2,4):
            for gain,add,slope,step in ((3,0,.5,.5),(2,-1,1,1),(3,1,.25,.25)):
                configs.append([512,0,1,minimum,gate,gain,add,slope,step])
    rows=[]
    for cfg in configs:
        opt=ref.copy();opt[78:78+len(cfg)]=cfg
        trial=[feed(d,opt) for d in train]
        rows.append(evaluate(train,base,trial,'_'.join(map(str,cfg))))
    save('witness/next/input-length.csv',rows)
    a=[x for x in rows if min(x[k] for k in ('train_seo','train_scene','inner_seo','inner_scene'))>=0]
    for x in sorted(a,key=lambda y:-(y['train_mean']+y['train_min']))[:10]:
        print(*x.values())
    print('Train + inner')
    for x in sorted(a,key=lambda y:-(y['train']+y['inner']))[:10]:print(*x.values())
if __name__=='__main__':scan()
