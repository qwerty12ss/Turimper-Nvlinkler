"""Opt-in experiment. Apply AFTER the POLICY20 installer to a stopped H12 copy only."""
import os,argparse,tempfile,json,csv,re,sys
from patch21 import *
def verify_sources():
    for line in (HERE/'sources.sha256').read_text().splitlines():
        digest,name=line.split()
        assert sha((HERE/name).read_bytes())==digest,name
    assert 'CPU21 PASS' in (HERE/'selftest.log').read_text()
    assert 'POLICY20 PASS' in (OLD/'bench.log').read_text()
def verify_gpu():
    proof=json.loads((HERE/'verified.json').read_text())
    assert proof['source']==sha((HERE/'sources.sha256').read_bytes())
    assert proof['result']==sha((HERE/'gpu.csv').read_bytes())
    assert proof['tree20']==sha((OLD/'tree20.so').read_bytes())
    assert proof['old']==sha(reference().encode()) and proof['patch']==check_p13(patch(reference()))
    rows=list(csv.DictReader(open(HERE/'gpu.csv')))
    assert len(rows)==108
    for b in ('alias9','p13'):
        for rank in [0,1]:
            g=[r for r in rows if r['backend']==b and int(r['rank'])==rank]
            assert [(int(r['code']),int(r['effective'])) for r in g if r['phase']=='fresh']==[
                (38,0),(138,1),(238,2),(338,1),(338,2),(338,0),(371,1),(71,0),(38,0)]
            assert [r['phase'] for r in g]==['fresh','online','promoted']*9
            assert all(int(r['matrix'])==24576*2048 and int(r['logits'])==7*24576 and int(r['bitdiff'])==0 for r in g)
            # changed_rows counts positions differing from the original map.
            # Online: seven protected slots and one temporary slot. Promoted:
            # the temporary value moves to slot 7, and slot 7's old value
            # replaces it at slot 480. Both positions now differ from the start.
            # Keep the original signed installer and GPU evidence intact.
            validate_transitions(g)
def validate_transitions(rows):
    cases=((38,0),(138,1),(238,2),(338,1),(338,2),(338,0),(371,1),(71,0),(38,0))
    phases=(('fresh',0),('online',8),('promoted',9))
    expected=[(k,code,effective,phase,changed) for k,(code,effective) in enumerate(cases)
              for phase,changed in phases]
    observed=[(int(r['step']),int(r['code']),int(r['effective']),r['phase'],int(r['changed_rows']))
              for r in rows]
    if observed!=expected:raise RuntimeError('Invalid POLICY21 slot transition sequence')
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('engine',type=Path)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--undo',action='store_true')
    args=parser.parse_args()
    e=args.engine.resolve()
    assert e.parent==LAB.resolve() and re.fullmatch(r'tp2-H12-round[0-9]+-engine-[0-9]+',e.name),e
    assert (e/'STOP').is_file() and e.stat().st_uid==os.getuid()
    def file(name):
        p=e/name
        assert p.parent==e and p.resolve()==p and not p.is_symlink()
        return p
    def put(p,data):
        assert p==file(p.name)
        with tempfile.NamedTemporaryFile(dir=e,delete=False) as t:
            t.write(data)
            temp=Path(t.name)
        temp.chmod(0o600);temp.replace(p)
    d=file('d7.py')
    old=file('d7.py.before21')
    mark=file('.policy21')
    control=file('policy12')
    items=[file(x) for x in ('lexicon21.py','lexicon21.u8')]
    prior=json.loads(file('.policy12').read_text())
    assert sha(file('tree7.so').read_bytes())==prior['tree']==sha((OLD/'tree20.so').read_bytes())
    if args.undo:
        info=json.loads(mark.read_text())
        assert sha(d.read_bytes())==info['new'] and sha(old.read_bytes())==prior['d7']
        for p in items:assert sha(p.read_bytes())==info[p.name]
        current=int(control.read_text().strip())
        assert 0<=current<400 and current%100<=71
        if not args.dry_run:
            if current>=100:put(control,(str(current%100)+'\n').encode())
            old.replace(d)
            for p in items:p.unlink()
            mark.unlink()
        print('POLICY21 undo ok','dry' if args.dry_run else 'restored')
        return
    verify_sources()
    assert all(not x.exists() for x in (old,mark,*items))
    assert file('method7').read_text().strip()=='-1'
    assert 0<=int(control.read_text().strip())<=71
    assert sha(d.read_bytes())==prior['d7']==sha(reference().encode())
    for name in ('map0.bin','map1.bin','refresh9.so'):
        assert sha(file(name).read_bytes())==sha((ORIG/name).read_bytes())
    if file('alias14.choice').exists():
        assert int(file('alias14.choice').read_text())==9
        for name in ('alias14.py','libalias14.so'):
            assert sha(file(name).read_bytes())==sha((HERE.parents[1]/'draftmath/alias14'/name).read_bytes())
    if file('stage13.choice').exists():
        assert json.loads(file('stage13.choice').read_text())['head']==4
    src=patch(d.read_text())
    manifest={'new':check_p13(src)}
    if (HERE/'verified.json').exists() or not args.dry_run:verify_gpu()
    else:print('POLICY21 dry only, GPU results pending')
    if not args.dry_run:
        for p in items:
            data=(HERE/p.name).read_bytes()
            put(p,data);manifest[p.name]=sha(data)
        put(old,d.read_bytes())
        put(mark,json.dumps(manifest).encode())
        put(d,src.encode())
    print('POLICY21',e.name,manifest['new'][:16],'dry' if args.dry_run else 'installed')
if __name__=='__main__':main()
