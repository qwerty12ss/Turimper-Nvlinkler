"""Keep three different H15 references explicit. Only the current warm run is paired."""
from summary import *
def archive():
    base=[json.loads(path.read_text())for path in sorted((D.parent/'H15-audit'/'results').glob('H15-*-warm/row.json'))]
    def total(k):return sum(r[k]for r in base)
    assert len(base)==6
    archived=list(csv.DictReader(open(D.parent/'H19-draft'/'data'/'final-summary.csv')))
    primary=next(x for x in archived if x['arm']=='H15')
    warm=[x for x in csv.DictReader(open(D/'data/six-summary.csv')) if x['k']=='all' and x['phase']=='warm']
    assert len(warm)==4 and all(int(x['requests'])==6 for x in warm)
    current={x['arm']:x for x in warm}
    refs=[('audit',total('generated'),total('cached'),total('windows'),total('decode_s'),total('wall_s')),
          ('historical',*[float(primary[k]) for k in ('generated','cache','windows','decode','wall')]),
          ('paired',*[float(current['H15'][k]) for k in ('tokens','cached','windows','decode_s','wall')])]
    rows=[]
    for label,tok,cached,windows,sec,wall in refs:
        assert (tok,cached,windows)==(47229,2350080,14864)
        rate=(tok-6)/sec
        for arm in ['H19','H22P','H22']:
            y=current[arm]
            speed=float(y['decode_tps'])
            row=dict(source=label,H15=rate,required=1.2*rate,H15_decode=sec,H15_wall=wall,arm=arm,tps=speed,
                     gain=100*(speed/rate-1),need_gain=100*(rate*1.2/speed-1),extra_s=float(y['decode_s'])-sec/1.2,
                     target_ms=1000*sec/1.2/int(y['windows']),target_windows=int(sec/1.2*1e3/float(y['win_ms'])))
            rows.append(row)
            print(label,arm,*[round(row[k],4)for k in ('H15','required','gain','need_gain','extra_s','target_ms','target_windows')])
    write('control.csv',rows)
if __name__=='__main__':archive()
