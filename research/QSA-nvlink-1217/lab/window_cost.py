"""Cross-check per-window differences against full-response costs. Use only A."""
from aggregate import A,load,save,avg
import math
def main():
    clean=[r for r in load(A/'data/six.csv') if r['phase']=='warm']
    short=load(A/'summary/short.csv')
    profiles=load(A/'summary/profile_us.csv')
    rows=[]
    for k in ('256','512'):
        def delta(table,metric):
            [r]=[x for x in table if x['session']=='A' and x['k']==k and x['version']=='H19' and x['metric']==metric]
            return float(r['delta'])
        short_us=1000*delta(short,'window_ms')
        qsa_us=delta(profiles,'span')
        for job in ['guide','print','scene','all']:
            sub=[r for r in clean if r['k']==k and (r['task']==job or job=='all')]
            def total(graphs,m):
                return math.fsum(float(r[m]) for r in sub if r['graph'] in graphs)/len(graphs)
            assert total('Ss','windows')==total('Bb','windows')
            windows=int(total('Ss','windows'))
            def dt(m):return 1000*(total('Bb',m)-total('Ss',m))
            d=dt('decode_s')
            w=dt('wall_s')
            s=short_us*windows/1000
            q=qsa_us*windows/1000
            us=d*1000/windows
            assert 0<qsa_us and 0<short_us and us>0
            rows.append(dict(k=k,job=job,windows=windows,wall_delta_ms=w,decode_delta_ms=d,
                             residual_ms=w-d,visible_delta_ms=dt('visible_stream'),ttft_delta_ms=dt('ttft_s'),
                             clean_per_window_delta_us=us,short_per_window_delta_us=short_us,
                             profile_qsa_delta_us=qsa_us,from_short_ms=s,from_qsa_profile_ms=q,
                             per_1000_windows_ms=us,
                             local_cut_for_parity_us=w*1000/windows,
                             local_cut_for_1pct_wall_gain_us=(w+10*total('Ss','wall_s'))*1000/windows))
            print(k,job,windows,*['%.3f'%v for v in (w,d,w-d,us,s,q,rows[-1]['local_cut_for_1pct_wall_gain_us'])])
    for name in ['wall_delta_ms','decode_delta_ms','residual_ms','from_short_ms','from_qsa_profile_ms','visible_delta_ms','ttft_delta_ms']:
        print(name,sum(r[name] for r in rows if r['job']=='all'))
    save('window_cost',rows)
if __name__=='__main__':main()
