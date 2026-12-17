"""Aggregate complete paired requests. Never average rates or mix audited and uninstrumented calls."""
import csv,statistics,json,collections
from pathlib import Path
from aggregate import save
F=Path(__file__).parent
def read(n):return list(csv.DictReader(n.open()))
def compare():
    fresh=read(F/'data/six.csv')
    old=read(F.parent/'H17-draft/data/six.csv')
    win=read(F.parent/'H18-window/data/six.csv')
    def key(r):return r['k'],r['task']
    cases=[key(r) for r in fresh if r['engine']=='H19' and r['phase']=='warm']
    by=collections.defaultdict(list)
    for label,series,arm,phase in [('H15',fresh,'H15','warm'),('H19',fresh,'H19','warm'),('H19-cold',fresh,'H19','cold'),('H15-archive',old,'H15','warm'),('H17-archive',old,'H17','warm'),('Window-archive',win,'Win','warm')]:
        for pair in cases:
            r,=[r for r in series if r['engine']==arm and r['phase']==phase and key(r)==pair]
            by[label].append(r)
    if not cases:return
    def series(rowset):
        s=lambda k:sum(float(x[k]) for x in rowset)
        return dict(n=len(rowset),generated=s('generated'),reason=s('reasoning_tokens'),windows=s('windows'),accepted=s('accepted'),proposed=s('proposed'),ttft=s('ttft_s'),visible=s('visible_stream'),cache=s('cached'),prefill=s('prefill_s'),decode=s('decode_s'),rate=(s('generated')-len(rowset))/s('decode_s'),pct=100*s('accepted')/s('proposed'),ms=1e3*s('decode_s')/s('windows'),wall=s('wall_s'))
    data=[];summ=[]
    for label,items in by.items():
        stats=series(items)
        print(label,*(round(stats[k],4) for k in ('rate','ms','windows','pct','ttft','visible','wall')))
        summ.append(dict(arm=label,**stats))
    for j,(k,task) in enumerate(cases):
        a,b=[by[arm][j] for arm in ['H15','H19']]
        assert a['generated']==b['generated'] and a['cached']==b['cached']
        row=dict(k=k,task=task,n=a['generated'],saved=int(float(a['windows'])-float(b['windows'])),h15=a['decode_tps'],h19=b['decode_tps'],gain=100*(float(b['decode_tps'])/float(a['decode_tps'])-1),wall_saved=float(a['wall_s'])-float(b['wall_s']),ttft_saved=float(a['ttft_s'])-float(b['ttft_s']),first_visible_saved=float(a['visible_stream'])-float(b['visible_stream']))
        data.append(row)
        print(k,task,row['n'],row['saved'],round(row['gain'],3),round(row['wall_saved'],3))
    save(F/'data/final-by-case.csv',data);save(F/'data/final-summary.csv',summ)
def agent_kl():
    rows=[]
    for p in (F/'results').glob('a*.kl'):
        for line in p.read_text().splitlines():
            r=json.loads(line)
            assert r['n']==r['m']==r['positions']==r['same_bits']==r['common'] and not r['bad_argmax'] and not r['max']
            rows.append(r)
    if rows:save(F/'data/agent-kl.csv',rows)
if __name__=='__main__':
    agent_kl()
    if (F/'data/six.csv').exists():compare()
