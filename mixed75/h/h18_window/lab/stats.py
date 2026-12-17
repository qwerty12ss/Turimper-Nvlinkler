from pathlib import Path
import csv,os,statistics as st
d=Path(os.environ['U']);h=Path(os.environ['h'])
def read(f):return list(csv.DictReader(f.open()))
def cols(rs,k):return [float(r[k]) for r in rs]
def total(rs,k):return sum(cols(rs,k))
def window(rs):return 1000*total(rs,'decode_s')/total(rs,'windows')
def summarize(rows,variant):
    wins=total(rows,'windows')
    print(variant,len(rows),int(wins),round(window(rows),5),round(100*total(rows,'accepted')/total(rows,'proposed'),4),*[round(total(rows,k),3) for k in ('decode_s','ttft_s','visible_stream','wall_s')])
def main():
    rows=read(d/'data/six.csv')
    old=read(h/'h15/data/requests.csv')
    out=[]
    for phase in ('warm','cold'):
        v=[r for r in rows if r['engine']=='Win' and r['phase']==phase]
        if not v:continue
        for baseline in ['archive','paired'] if phase=='warm' else ['archive']:
            control=old if baseline=='archive' else rows
            comp=[(next((r for r in control if r['k']==s['k'] and r['task']==s['task'] and r['engine']=='H15' and r['phase']==phase),None),s) for s in v]
            pairs=[(r,s) for r,s in comp if r]
            if not pairs:continue
            for key,grp in [('all',pairs)]+[(r['k']+'-'+r['task'],[(r,s)]) for r,s in pairs]:
                a,b=zip(*grp)
                for r,s in grp:
                    assert all(int(float(s[k]))==int(float(r[k])) for k in ['generated','windows','proposed','accepted','image','prompt','cached'])
                record=dict(phase=phase,control=baseline,key=key,requests=len(grp),tokens=int(total(b,'generated')),windows=int(total(b,'windows')),ref_ms=window(a),new_ms=window(b),save_pct=100*(1-window(b)/window(a)),speed_pct=100*(total(a,'decode_s')/total(b,'decode_s')-1),accept=100*total(b,'accepted')/total(b,'proposed'))
                for k in ('prefill_s','ttft_s','visible_stream','decode_s','wall_s'):
                    record['ref_'+k]=total(a,k);record['new_'+k]=total(b,k)
                out.append(record)
                print(phase,baseline,key,*[round(record[k],4) for k in ('ref_ms','new_ms','save_pct','speed_pct')])
                if key=='all':summarize(a,'base');summarize(b,'candidate')
    if out:
        with (d/'data/totals.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=out[0],lineterminator='\n');w.writeheader();w.writerows(out)
if __name__=='__main__':main()
