from audit12 import *
def main():
    variants=join.table(series('r6','tree screen transfer edit mixed lex-ab lex-c lex-more lex-edit lex-mixed validation holdout'))
    control=join.table(['h10-short'])['base']
    selected=read('r6-final')['candidate']
    tasks=[];reps=[]
    for arm in ['base','p38',selected]:
        assert set(variants[arm])==set(control)
        for k,r in variants[arm].items():
            join.normalize(r+control[k])
            def totals(x):return st.mean(i['ttft_s']+i['decode_s'] for i in x)
            tasks.append(dict(arm=arm,case=k,group=next(u for u,l in groups.items() if k in l),repeats=len(r),same_windows=int(len({x['windows'] for x in r})==1),same_accepted=int(len({x['accepted'] for x in r})==1),gen=r[0]['generated'],h10_s=totals(control[k]),r6_s=totals(r),saved_s=totals(control[k])-totals(r)))
        for i in range(3):
            series1=[join.normalize([variants[arm][k][i]]) for k in hh]
            assert all(len(variants[arm][k])==3 and variants[arm][k][i]['rep']==i for k in hh)
            reps.append(dict(arm=arm,repetition=i+1,**join.aggregate(series1)))
    join.save(root/'timing-cases.csv',tasks);join.save(root/'heldout-repeats.csv',reps)
    chosen=[x for x in tasks if x['arm']==selected]
    print('TTFT + decode',sum(x['saved_s']>0 for x in chosen),len(chosen),round(st.mean(x['saved_s'] for x in chosen)*1000,3))
    assert all(x['same_accepted'] and x['same_windows'] for x in tasks)
if __name__=='__main__':main()
