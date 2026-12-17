from sixth import *
def once(label):
    decision=load(label+'-final')
    candidate=decision['candidate']
    assert decision['tree']==hashlib.sha256((engine/'tree7.so').read_bytes()).hexdigest()
    assert decision['fit']==hashlib.sha256(struct.pack('<60f',*fromtable(candidate))).hexdigest()
    # Do not open the final outputs for ranking, including on a resumed run.
    sets=['tree','screen','transfer','edit','mixed','lex-ab','lex-c','lex-more','lex-edit','lex-mixed']
    sets+=[s for s in ('oa','ob','oc','ox') if (runs/(label+'-'+s)/'done').exists()]
    avail={}
    for s in sets:
        x=get(label+'-'+s)
        for k in {r['case'] for r in x}:
            avail.setdefault(k,set()).update(r['variant'] for r in x if r['case']==k)
    missing=[k for k in A+B+C+list(more)+list(edits)+list(mixed) if candidate not in avail[k]]
    if missing and time.time()+6*2*len(missing)<1797396270:
        run(label+'-completion',missing,[candidate])
    if time.time()<1797396590:
        run(label+'-events',['color','pylist','trail','review'],[candidate+'_meter'],ref='base_meter')
if __name__=='__main__':once(sys.argv[1])
