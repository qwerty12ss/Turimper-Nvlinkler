from targets import *
def stats():
    funnel=list(csv.DictReader(open('funnel.csv')))
    rates=list(csv.DictReader(open('targets.csv')))
    table=[]
    for row in rates:
        k,t=row['k'],row['task']
        table_d=[r for r in funnel if r['k']==k and r['task']==t and r['section']=='all']
        assert len(table_d)==7
        a=np.array([float(r['passed'])/float(r['entered']) for r in table_d])
        def gain(pp):
            z=a.copy();z[:3]=np.minimum(1,z[:3]+pp*.01)
            return (np.cumprod(z)-np.cumprod(a)).sum()
        def find(minimum):
            lo=0;hi=100
            assert gain(hi)>minimum
            for _ in range(50):
                mid=(hi+lo)/2
                if gain(mid)<minimum:lo=mid
                else:hi=mid
            return round(hi,4)
        q=float(row['productive']);base=float(row['step'])
        item=dict(k=k,task=t,**{f'passed_{i+1}_pct':round(100*p,4) for i,p in enumerate(a)})
        item.update(pp_first3_only=find(.2*q),pp_first3_at_13_40=find(1.2*13.4/base*q-q),pp_first3_if_6pp=find(.42),pp_first3_cut_0_4=find((1.2*(base-.4)/base-1)*q),pp_first3_cut_0_8=find((1.2*(base-.8)/base-1)*q),pp_first3_cut_1_1=find((1.2*(base-1.1)/base-1)*q),projected_tps_13_40_plus6=round((q+.42)/.0134,3),projected_gain_pct=round(100*((q+.42)*base/13.4/q-1),3))
        table.append(item)
    return table
if __name__=='__main__':
    save('frontier.csv',stats())
