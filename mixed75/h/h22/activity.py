"""Measure learning events independently of aggregate token timings."""
from summary import *
def process():
    src=[json.loads(line) for line in open(D/'data/long-activity.jsonl')]
    assert len({(r['arm'],r['k'],r['task']) for r in src})==len(src)
    rows=[]
    for z in src:
        label='H22' if z['arm']=='main' else 'H22P'
        states=z['runs']
        x=states[1 if label=='H22' else 0]
        assert len(states)==(3 if label=='H22' else 2)
        assert all(t['trained_windows']==t['windows']-2 and not t['skips'] for t in states)
        assert len({json.dumps([y[k]for k in ('rms','steps','source','publishes','trained_windows','rows','teacher_hits','tokens','modified')],sort_keys=True)for y in states})==1
        assert len(set(x['steps'].values()))==1
        assert len(x['steps'])==(10 if label=='H22' else 1)
        row=dict(arm=label,k=z['k'],task=z['task'],source=x['source'],steps=x['steps']['P'],packets=x['packets'],
                 updates=x['publishes'],queue=x['wait_slots'],skips=x['skips'],windows=x['windows']-1,rows=x['rows'],
                 candidates=x['available'],teacher=x['teacher_hits'],teacher_rows=x['teacher_rows'],
                 D=x['modified'].get('D',0),J=x['modified'].get('J',0),norm=x['norm_err'],early=x['early_error'],
                 cpu_ms=x['cpu_ms'],ms_median=x['ms'][0],ms_p95=x['ms'][1],ms_max=x['ms'][2],
                 publish_ms=x['publish_ms'],install_ms=x['install_ms'],ack_ms=x['ack_ms'])
        rows.append(row)
    write('activity.csv',rows)
    for arm in ['H22P','H22']:
        q=[r for r in rows if r['arm']==arm]
        if q:print(arm,len(q),*[round(sum(a[k]for a in q),3)for k in ('windows','steps','packets','updates','queue','skips','teacher','teacher_rows','cpu_ms','publish_ms','install_ms')],max(x['steps']for x in q))
if __name__=='__main__':process()
