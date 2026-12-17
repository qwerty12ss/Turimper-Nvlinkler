"""Audit the aggregate lab results without the prompts, request keys or model."""
import csv,hashlib,math,json,sys
from pathlib import Path
D=Path(__file__).resolve().parent
def read(n):
    with (D/'data'/n).open() as f:return list(csv.DictReader(f))
def exact(n,amount,count):
    rows=read(n)
    assert len(rows)==count
    for r in rows:
        assert len({int(r[k])for k in ('n','m','common','positions','same_bits')})==1
        assert not any(float(r[k])for k in ('bad_argmax','changed_ids','changed_logits','max_abs','mean','max','p95'))
    assert sum(int(x['positions']) for x in rows)==amount
    print(n,count,amount,'exact')
def run():
    assert sys.flags.optimize==0
    if (D/'SHA256SUMS').exists():
        for line in (D/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert hashlib.sha256((D/f).read_bytes()).hexdigest()==h,f
    exact('short-kl.csv',1674,27)
    exact('fused-short-kl.csv',1302,21)
    exact('agent-kl.csv',2*18427,94)
    exact('six-kl.csv',47229,6)
    agents=read('runs.csv')
    assert len(agents)==1457
    baseline={}
    for r in agents:
        task=r['project'],r['sid'],r['idx']
        value=tuple(r[k] for k in ('id_hash','message_hash','prompt_hash','finish','action','cached','generated'))
        assert baseline.setdefault(task,value)==value
        assert not int(float(r['preemptions']))
    assert len(baseline)==47
    for arm in ['FH15','FH17','FWSP_11','FWSP_63']:
        expected,=[r for r in read('paired-agents.csv') if r['arm']==arm]
        rows=[r for r in agents if any(r['tag'].startswith(pre+arm[1:]+'-')for pre in ('fr','fc'))]
        tot=lambda k:sum(float(r[k])for r in rows)
        assert len(rows)==47 and tot('generated')==18427
        assert abs(float(expected['tps'])-(18427-47)/tot('decode_s'))<1.e-6
        assert abs(float(expected['accept'])-100*tot('accepted')/tot('drafted'))<1.e-6
    for n,count in [('short.csv',75),('fused-short.csv',63)]:
        rows=read(n)
        assert len(rows)==count
        for r in rows:
            assert int(r['image_tokens'])==1024
            assert int(r['cached']) in (0,129024,260352,523008)
    rows=read('six.csv')
    assert len(rows)==30
    for k in ['256','512']:
        for task in ['guide','print','scene']:
            q=[r for r in rows if r['k']==k and r['task']==task]
            assert len(q)==5 and len({r['generated']for r in q})==1
            for r in q:
                assert r['finish']=='stop' and int(r['image'])==1024 and int(r['prompt'])==int(k)*1024
                assert int(r['cached'])==(0 if r['phase']=='cold' else (260352 if k=='256' else 523008))
                assert r['graph']==('S' if r['engine']=='H19' else 'V')
                assert int(r['mask19'])==(11 if r['engine']=='H19' else 0)
    for arm in ['H15','H19']:
        q=[r for r in rows if r['engine']==arm and r['phase']=='warm']
        tot=lambda k:sum(float(r[k])for r in q)
        assert len(q)==6 and tot('generated')==47229
        a,=[r for r in read('final-summary.csv')if r['arm']==arm]
        assert abs(float(a['rate'])-(47229-6)/tot('decode_s'))<1.e-6
        assert int(float(a['windows']))==tot('windows')
        print(arm,'warm',round(float(a['rate']),4),tot('windows'),round(tot('wall_s'),4))
    print('H19 results verified')
if __name__=='__main__':run()
