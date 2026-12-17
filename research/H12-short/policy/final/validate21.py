"""Independent CPU reconstruction of changed_rows. Does not alter any signed artifact."""
import csv,copy
from fixtures21 import *
import install21 as checked
def main():
    checked.verify_sources()
    checked.verify_gpu()
    prompts=synthetic_inputs()
    by_rank={}
    for rank in [0,1]:
        raw=static_order(rank)
        for step,(code,key,effective) in enumerate(scenarios()):
            origin,slots=by_mode(rank,code,prompts[key],effective)
            eligible=raw[~np.isin(raw,origin)]
            first=eligible[:7].copy()
            spare=int(next(t for t in eligible[7:] if t//2048!=first[-1]//2048))
            online=origin.copy()
            online[slots[:7]]=first
            online[slots[480]]=spare
            # This retained displaced value is unique to the former protected
            # position. It differs from the original occupant at index 480.
            promoted=online.copy()
            promoted[slots[7]]=online[slots[480]]
            promoted[slots[480]]=online[slots[7]]
            for phase,m,changed,newids in (('fresh',origin,0,0),('online',online,8,8),('promoted',promoted,9,8)):
                assert len(np.unique(m))==24576
                assert int((origin!=m).sum())==changed
                assert np.setdiff1d(m,origin).size==newids
                by_rank[rank,step,phase]=changed
            assert np.count_nonzero(online!=promoted)==2 and np.array_equal(np.sort(online),np.sort(promoted))
    rows=list(csv.DictReader(open(HERE/'gpu.csv')))
    rejected=0
    for backend in ('alias9','p13'):
        for rank in [0,1]:
            g=[r for r in rows if r['backend']==backend and int(r['rank'])==rank]
            checked.validate_transitions(g)
            for i,row in enumerate(g):
                real=int(row['changed_rows'])
                assert real==by_rank[rank,int(row['step']),row['phase']]
                for field in ('step','code','effective','phase','changed_rows'):
                    damaged=copy.deepcopy(g)
                    damaged[i][field]='wrong' if field=='phase' else str(int(row[field])-1)
                    try:checked.validate_transitions(damaged)
                    except RuntimeError:rejected+=1
                    else:raise AssertionError((backend,rank,i,field))
    assert rejected==540
    print('CPU21 transition fixtures PASS, 108 GPU records matched, 540 corruptions rejected')
    print('GPU elements compared',sum(int(r['matrix']) for r in rows),'logits',sum(int(r['logits']) for r in rows),
          'mismatches',sum(int(r['bitdiff']) for r in rows))
if __name__=='__main__':main()
