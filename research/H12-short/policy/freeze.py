from screen import *
def vector(w,e,i):
    v=DEFAULT.copy()
    v[16]=w;v[6]=-.05*e;v[3]=1-.25*i
    return v
labels={'D3':[4,0,0],'W5':[5,0,0],'W7':[7,0,0],'E':[4,1,0],'I':[4,0,1],'W7E':[7,1,0],'W7I':[7,0,1],'W7EI':[7,1,1]}
lock=dict(train=['seo','scene'],holdout=['jsonedit','guide'],train_fraction=.75,label='W7EI',secondary='W5',arms=labels,
          rules='No tuning on holdout. Compare ablations after locking primary W7EI and width-only W5. Guard validation using live paired short traces.')
f=ROOT/'lock.json'
if not f.exists():f.write_text(json.dumps(lock,indent=2))
assert json.loads(f.read_text())==lock
if __name__=='__main__':
    rows=[]
    for name in ('seo','scene','jsonedit','guide'):
        d=Task(name)
        for key,(w,e,i) in labels.items():
            p=vector(w,e,i)
            pred,diag=d.predict(p)
            fields=('train','inner') if name in lock['train'] else ('valid',)
            for segment in fields:
                rec=dict(task=name,split=segment,policy=key,windows_total=d.n,d3_tree_mismatches=d.base_mis,**d.score(pred,segment))
                rows.append(rec)
                if key=='W7EI' or segment=='valid':
                    print(name,segment,key,rec['net'],rec['wins'],rec['loss'],rec['gain'],rec['cost'],rec['pct_pt'],rec['useful'])
    save('evaluation.csv',rows)
