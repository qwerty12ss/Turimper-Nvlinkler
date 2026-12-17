from pathlib import Path
import math,csv,sys,json,statistics as st
D=Path(__file__).resolve().parent
def read(n,ext='jsonl'):
    return list(map(json.loads,(D/'results'/f'{n}.{ext}').read_text().splitlines()))
def emit(f,rows):
    with (D/'data'/f).open('w') as stream:
        writer=csv.DictWriter(stream,rows[0].keys(),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
def summary(rows):
    def total(k):return sum(r[k] for r in rows if r[k]!=None)
    seconds=total('decode_s');used=total('generated')-len(rows);windows=int(total('windows'))
    return dict(n=len(rows),tokens=total('generated'),cached=total('cached'),prompt=total('prompt'),windows=windows,accepted=int(total('accepted')),
              drafted=int(total('drafted')),pct=100*total('accepted')/total('drafted'),tps=used/seconds,window_ms=1000*seconds/windows,decode_s=seconds,
              wall_s=total('wall_s'),prefill_s=total('prefill_s'),ttft_s=total('ttft_s'),visible_s=total('visible_s'),boundary_ms=(total('prep_ms')+total('finish_ms'))/len(rows))
def groups(rows):
    seen=set();projects=set()
    for r in rows:
        k=r['project'],r['sid']
        r['stage']='continuation' if k in seen else ('initial' if k[0] not in projects else 'new')
        seen.add(k);projects.add(k[0])
    out={'all':rows}
    for r in rows:
        for k in (r['project'],r['project']+r['sid'],r['stage'],r['action']):out.setdefault(k,[]).append(r)
    return out
def report(names):
    allrows=[];agg=[]
    for name in names:
        rows=read(name)
        for label,sub in groups(rows).items():
            s=summary(sub)
            agg.append(dict(name=name,group=label,**s))
            if label=='all':
                print(name,*[round(s[k],3) for k in ('n','tokens','cached','windows','pct','tps','window_ms','wall_s','boundary_ms')])
        allrows+=rows
    emit('runs.csv',allrows);emit('totals.csv',agg)
if __name__=='__main__':report(sys.argv[1:])
