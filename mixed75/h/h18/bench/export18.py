"""Aggregate publicly shareable counters, no messages or adapter vectors."""
from stats18 import *
def write():
    main=['r1'+x for x in ('H15','H17','S','P','SP')]+['c1'+x for x in ('H15','H17','S','SP')]
    main+=[x for x in ('r1D','c1D') if (D/'results'/f'{x}.jsonl').is_file()]
    report(main)
    live=read('real1')+read('code1')
    emit('first.csv',live)
    allrows=[];checks=[]
    for group,arms,ref in [('a1',('H15','H17','SP'),'r1'),('ac1',('H15','H17','SP'),'c1')]:
        for arm in arms:
            path=D/'results'/f'{group}{arm}.jsonl'
            if not path.is_file():continue
            for r in read(group+arm):
                base=read(ref+arm)[r['idx']]
                allrows.append({f:r[f] for f in ('tag','idx','arm','project','sid','source','prompt','cached','generated','id_hash','prompt_hash','message_hash','windows','accepted','drafted','finish')})
                assert all(base[k]==r[k] for k in ('cached','prompt','id_hash','message_hash','prompt_hash','generated','finish'))
            if (D/'results'/f'{group}{arm}.kl').is_file():checks+=read(group+arm,'kl')
    if allrows:emit('audit.csv',allrows)
    if checks:emit('agent-kl.csv',checks)
    if (D/'results'/'continuous.jsonl').is_file():emit('continuous.csv',read('continuous'))
    both=[];deltas=[]
    for arm in ('H15','H17','S','SP','D'):
        if 'c1'+arm not in main:continue
        a,b=[read(x+arm) for x in ('r1','c1')]
        both.append(dict(arm=arm,**summary(a+b)))
        for series,rows in [('r1',a),('c1',b)]:
            control=read(series+'H17')
            for (name,g) in groups(rows).items():
                if name not in ['all','continuation','new','initial','write_tests','final','write_file','read_tests','run_tests','read_source'] and name[-1] not in 'ABCD':continue
                ctr=groups(control)[name]
                s,r=summary(g),summary(ctr)
                changes=[x['windows']-y['windows'] for x,y in zip(ctr,g)]
                deltas.append(dict(series=series,arm=arm,group=name,n=len(g),tokens=s['tokens'],pct=s['pct'],tps=s['tps'],saved=sum(changes),wins=sum(x>0 for x in changes),ties=changes.count(0),losses=sum(x<0 for x in changes),speed17=100*(s['tps']/r['tps']-1),pp17=s['pct']-r['pct'],wall_delta17=s['wall_s']-r['wall_s']))
    emit('both.csv',both);emit('breakdown.csv',deltas)
if __name__=='__main__':write()
