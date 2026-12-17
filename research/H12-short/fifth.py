from advance import *
from jobs import edits
def stage(label,lim):
    after=load('r4-transfer-select')
    search=uniq(['p3','p24','p30','p38','p40','p44','p46']+after[:2]+['p'+str(x) for x in range(48,lim+1)])
    ra=run(label+'-tree',A+B,search)
    candidates=uniq(shortlist(ra,5)+['p38','p40','p44']+[k for k in ['p50','p52','p66','p71'] if k in search])
    freeze(label+'-coarse',candidates)
    rb=run(label+'-screen',C,candidates)
    initial=joint([ra,rb])
    stats.save(src/(label+'-joint.csv'),initial)
    tags=uniq([r['variant'] for r in initial if qualified(r)][:4]+['p38','p40','p44']+[k for k in ['p50','p52','p71'] if k in search])
    freeze(label+'-filtered',tags)
    rc=run(label+'-transfer',list(more),tags)
    rd=run(label+'-edit',list(edits),tags)
    ranked=joint([ra,rb,rc,rd])
    stats.save(src/(label+'-finalists.csv'),ranked)
    selected=[r['variant'] for r in ranked if qualified(r)]
    top=(selected or ['base'])[0]
    freeze(label+'-short',dict(candidate=top,picks=selected,sets=['tree','screen','transfer','edit']))
    log('FINALISTS',ranked[:4])
if __name__=='__main__':stage(sys.argv[1],int(sys.argv[2]))
