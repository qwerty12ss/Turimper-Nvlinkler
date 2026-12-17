"""Private 128K APC causal probe. Run from E via bash lab.sh -B; no tuning writes."""
import argparse, copy, hashlib, json, os, re, secrets, struct, sys, time
from pathlib import Path
import requests

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/'H11-tests/apc'))
import client as C
from inputs import Case, judge, Data, match
C.ENG = Path.cwd()
os.umask(0o077)

class Track(dict):
    def setdefault(self,key,value):
        self.last = value
        return super().setdefault(key,value)

def sha(ids):
    return hashlib.sha256(struct.pack('<%di'%len(ids),*ids)).hexdigest()

def sequence(order):
    for i,branch in enumerate(order):
        if branch=='A':
            reqs = [('cold','F',Case('cold').task),('repeat','F',Case('cold').task),
                    ('edit','F',judge),('replace','I',judge),('add','IF',judge),
                    ('warm','IF',judge),('again','IF',judge)]
        elif branch=='C':
            reqs=[('anchor','I',judge),('add','IF',judge),('warm','IF',judge),('again','IF',judge)]
        else:
            reqs = [('cold','IF',judge),('warm','IF',judge),('again','IF',judge)]
        for label,images,task in reqs:
            yield Case(f'{i+1}{branch}_{label}',images,task,salt=i)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--order',choices=('AB','BA','ABBA','BAAB','A','B','C','CB','BC'),default='AB')
    p.add_argument('--port',type=int,default=18753)
    p.add_argument('--out',type=Path)
    p.add_argument('--marker',type=Path)
    p.add_argument('--trace',choices=('warm','all','last','pair'),default=None)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    C.BASE=f'http://127.0.0.1:{a.port}'
    data=Data()
    seq=list(sequence(a.order))
    anchor=copy.copy(data)
    if 'C' in a.order:
        # Force the last saved natural boundary to land at 124416. No cache-control flags.
        anchor.pre=anchor.pre[:-1800]
        anchor.post=''
        c=Case('anchor','I',judge)
        ids,_=anchor.render(c)
        target=Case('add','IF',judge)
        common=match((c,ids),(target,data.render(target)[0]),data.img)
        C.require(len(ids)//2304==54 and 124416<=common<126720,'bad_anchor')
    def fixture(c):
        return anchor if c.label.endswith('_anchor') else data
    if a.dry_run:
        history=[]
        for c in seq:
            ids,_=fixture(c).render(c)
            limit=max([0]+[match(prev,(c,ids),data.img) for prev in history])
            print(c.label,len(ids),ids.index(data.img),limit,sha(ids)[:16])
            fixture(c).body(c,'cpu-only')
            history.append((c,ids))
        return
    C.require(C.ENG.name.startswith(('tp2-H12-','tp2-H13-')),'wrong_lab')
    C.require(C.read('policy12')=='138','expect_policy138')
    C.flags()
    out=(a.out or here/('run-'+time.strftime('%Y%m%d-%H%M%S')+'-'+a.order)).resolve()
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    print('APC output',out,flush=True)
    state=dict(order=a.order,planned=len(seq),policy=138,complete=False,trace=a.trace)
    seen,history,rows,generated=Track(),[],[],{}
    salts=[secrets.token_hex(24) for _ in a.order]
    suffix=secrets.token_hex(5)
    marker=a.marker
    if marker:
        C.require(marker.absolute()==C.ENG/'.apc13-current','unexpected_marker')
        marker.touch(mode=0o600,exist_ok=False)
    try:
        with requests.Session() as s:
            s.trust_env=False
            s.headers['Authorization']='Bearer '+C.read('state/key')
            for c in seq:
                d=out/c.label
                d.mkdir(mode=0o700)
                if marker:
                    if a.trace=='all' or (a.trace=='pair' and c.images=='IF' and not c.label.endswith('_again')) or (a.trace=='warm' and c.label.endswith('_warm')) or (a.trace=='last' and c.label.endswith('_again')):
                        (d/'trace').touch()
                    tmp=d.parent/'.current.tmp'
                    tmp.write_text(str(d)+'\n')
                    if tmp.stat().st_dev!=marker.parent.stat().st_dev:
                        tmp.unlink()
                        tmp=marker.parent/('.apc13-tmp-'+suffix)
                        tmp.write_text(str(d)+'\n')
                    tmp.replace(marker)
                s.headers['X-Request-Id']=f'apc13-{suffix}-{c.label}'
                print('start',c.label,flush=True)
                pos=C.flags()
                row=C.run_case(s,fixture(c),c,salts[c.salt],history,seen)
                tokens,txt,label=seen.last
                C.require(label==c.label,'missing_output')
                (d/'generated.json').write_text(json.dumps(tokens)+'\n')
                log=C.peek(pos)
                routes=re.findall(r'unique routes by format .*?\[\[(\d+), (\d+), (\d+)\]',log)
                ok=all(f'H12 tree 138 rank {r} option13 1' in log and f'H12 lex 138 rank {r} base 38 requested 1 active 1' in log for r in (0,1))
                row.update(verified138=ok,output_sha=sha(tokens),text_sha=hashlib.sha256(txt.encode()).hexdigest(),
                           prompt_sha=sha(history[-1][1]),logits=(d/'first.npy').is_file(),
                           pp_routes=','.join(routes[-1]) if routes else None)
                if c.images=='IF':
                    for other,ids in generated.items():
                        row['common_'+other]=next((j for j,(x,y) in enumerate(zip(ids,tokens)) if x!=y),min(len(ids),len(tokens)))
                    generated[c.label]=tokens
                rows.append(row)
                print(c.label,row['cached'],row['received'],row['output_sha'][:12],row['pp_routes'],'answer',row['answer_ok'],'flags',row['flags_verified'],ok,'logits',row['logits'],flush=True)
                C.store(out,rows,state)
                C.require(row['cache_safe'] and row['usage_ok'] and not row['preemptions'],'unsafe_or_preempted')
                C.require(row['flags_verified'] and ok,'wrong_flags')
            state['complete']=True
            C.store(out,rows,state)
    finally:
        if marker:marker.unlink(missing_ok=True)
if __name__=='__main__':
    try: main()
    except Exception as exc:
        print('APC error',str(exc) if isinstance(exc,C.Problem) else type(exc).__name__,flush=True)
        sys.exit(2)
