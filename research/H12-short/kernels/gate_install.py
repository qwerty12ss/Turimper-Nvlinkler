"""Overlay an explicitly measured, exact gate projection on a stopped test clone."""
from stage4_install import *
from gen_gate16 import variants
GATE=SITE+'model_executor/layers/fused_moe/router/gate_linear.py'
GATE_LIB=SITE+'gate16.so'
GATE_HELP=SITE+'gate16_runtime.py'
K7='rev2/k7_routes.py'
ROLL='.h12-gate16'
BASELINE={GATE:'18583f5a25cb2c64fc6708923ec0bf601815629fc7f72659ab2d50ecfc891575',
          K7:'b3c524721ff3e717422d818c1730ca286a7c07f4ca96f4870c76dc5e51d5ac43'}
FILES={GATE_LIB,GATE_HELP,GATE,K7}
def validate():
    d=HERE/'gate16-results'
    assert d.resolve()==d
    known=set()
    for line in (d/'pass.sha256').read_text().splitlines():
        sig,name=line.split()
        assert (HERE/name).resolve().is_relative_to(HERE)
        assert sig==digest((HERE/name).read_bytes()),name
        known.add(name)
    assert {'gatepass.py','gate16.py','gate16.cu','gate16.so','gen_gate16.py','gate16_runtime.py',
            'bench.py','opt.so','keep8.so','keep_runtime.py','cache_cpu.py','word_base.py','stage4_install.py'}<=known
    assert {d.name+'/'+name for name in ('choice.json','summary.csv','projection.csv','matrix-3.csv','matrix-4.csv')}<=known
    c=json.loads((d/'choice.json').read_text())
    key=c['selected'];assert key,'No exact winning gate projection on both GPUs'
    a=c['scores'][key]
    assert key=='g'+str(a['config']['code'])
    assert {d.name+'/'+name for name in ('verify-route-checks.csv','verify-projection-checks.csv','raw.csv')}<=known
    p=[r for r in csv.DictReader(open(d/'projection.csv')) if r['variant']==key]
    assert len(p)==2 and {int(r['gpu']) for r in p}=={3,4}
    for r in p:
        assert int(r['real_logit_count'])==120*2048 and int(r['stress_logit_count'])>=86*2048
        assert int(r['real_bitdiff'])==int(r['stress_bitdiff'])==0 and int(r['first_failed'])==-1
        assert all(int(r[k])==v for k,v in a['config'].items())
        matrix=list(csv.DictReader(open(d/('matrix-'+r['gpu']+'.csv'))))
        assert len(matrix)>=206 and all(int(row[key])==0 for row in matrix)
    for part,rounds in (('route',17),('projection',13)):
        s=a[part]
        assert s['median']>=8 and s['floor']>0 and s['positive']==6 and s['pairs']==6*rounds
        assert s['hold_median']>=8 and s['hold_pairs']==4*rounds
        assert s['wins']>=.78*s['pairs'] and s['hold_wins']>=.78*s['hold_pairs']
        for f in ('verify-'+part+'-checks.csv','summary.csv'):
            rows=[r for r in csv.DictReader(open(d/f)) if r['variant']==key and r.get('op',r.get('phase'))==part]
            assert len(rows)==6 and {(int(r['k']),int(r['gpu'])) for r in rows}=={(k,g) for k in (128,256,512) for g in (3,4)}
            if f=='summary.csv':assert all(int(r['rounds'])==rounds and float(r['saved_us'])>0 for r in rows)
            else:assert all(int(r['bitdiff'])==0 for r in rows)
    return dict(a['config'],native=c['native'],keep=c['r5']['keep'])

def files_for(d,v):
    real(d)
    assert not (d/ROLL).exists()
    assert before(d,BACK,[TOP,OPT,RUN])['joint']==838
    assert (d/OPT).read_bytes()==(HERE/'opt.so').read_bytes()
    if v['keep']:
        prev=before(d,backup('keep8'),ALLOW4['keep8'])
        assert prev==validated('keep8') and prev['mode']==v['keep']
    else:
        assert not (d/backup('keep8')).exists()
        before(d,BACK,[RHELP,'mixed.py'])
    assert set(v)=={'code','flip','warps','depth','cache','native','keep'}
    assert tuple(v[n] for n in ('code','flip','warps','depth','cache')) in set(variants())
    assert set(v['native'])=={'torch','cuda','fp16_reduced','fp16_acc'}
    assert all(type(x)==str for x in v['native'].values())
    for name in FILES:
        p=d/name
        assert p.resolve()==p and not p.is_symlink() and p.parent.resolve().is_relative_to(d)
        if name in BASELINE:assert digest(p.read_bytes())==BASELINE[name]
        else:assert not p.exists()
    shim=once((HERE/'gate16_runtime.py').read_text(),'CONFIG=None','CONFIG='+repr(v))
    gate=once((d/GATE).read_text(),'        base_output = super().forward(x)',"""        if x.shape == (8, 2048) and x.dtype == torch.float16 and x.is_cuda:
            from vllm.gate16_runtime import try_gate
            result = try_gate(self, x)
            if result is not None:
                return self._return(result)
        base_output = super().forward(x)""")
    k7=once((d/K7).read_text(),'  mixed.install(pool)',"""  mixed.install(pool)
  from vllm.gate16_runtime import initialize as initialize_gate
  initialize_gate(model,pool)""")
    out={GATE_LIB:(HERE/'gate16.so').read_bytes(),GATE_HELP:shim.encode(),GATE:gate.encode(),K7:k7.encode()}
    for name,b in out.items():
        if name.endswith('.py'):compile(b,name,'exec')
    return out

def store_gate(d,files,cfg):
    try:
        base.BKP=ROLL
        base.commit(d,files,cfg)
    finally:base.BKP=BKP

def undo_gate(d,dry=False):
    real(d)
    q=d/ROLL;assert q.resolve()==q
    files=json.loads((q/'manifest.json').read_bytes())['files']
    saved={}
    for i,r in enumerate(files):
        name=r['path'];p=d/name
        assert name in FILES and p.resolve()==p and digest(p.read_bytes())==r['after']
        source=(q/str(i)).read_bytes() if r['before'] else None
        if source is not None:assert digest(source)==r['before']==BASELINE[name]
        saved[name]=source
    assert set(saved)==FILES
    if dry:return
    for name,b in reversed(list(saved.items())):real(d);place(d/name,b)
    for i,_ in enumerate(files):(q/str(i)).unlink(missing_ok=True)
    (q/'manifest.json').unlink();q.rmdir()

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('engine',type=Path)
    a.add_argument('--undo',action='store_true');a.add_argument('--dry-run',action='store_true')
    x=a.parse_args();d=x.engine.resolve()
    if x.undo:undo_gate(d,x.dry_run);print('H12 gate16 restored',x.dry_run)
    else:
        cfg=validate();files=files_for(d,cfg)
        if not x.dry_run:store_gate(d,files,cfg)
        print('H12 gate16',cfg,'dry' if x.dry_run else 'installed')
