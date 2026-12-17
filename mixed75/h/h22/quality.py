"""Use original 16 tests and pre-existing review. Never save prompt, answer or identifiers."""
from summary import *
A=D.parent/'H15-audit'/'results'
bench=D.parent/'qwen4-35b-sm75-tp2-20261204/performance/weicj-fp8-repeat-tp2-20261211'
sys.path.insert(0,str(bench))
from grade import grade
from review import interpret
import hashlib
def evaluate(old=False):
    if not old:
        assert (D/'finished-six').is_file()
        final=Path((D/'root').read_text().strip())/'final'
    rows=[]
    for k in (256,512):
        for task in ('guide','print','scene'):
            ctrl=A/f'H15-{k}-{task}-warm'
            def read_answer(d):
                return (d/f'{task}.txt').read_bytes(),json.loads((d/'ids.json').read_bytes())
            text,tokens=read_answer(ctrl)
            dest=[ctrl] if old else sorted(final.glob(f'*-{k}-{task}-*'))
            if not old:assert len(dest)==8
            for z in dest:
                assert read_answer(z)==(text,tokens)
                m=json.loads((z/(task+'.json')).read_text())
                assert m['finish']=='stop' and m['request_limit'] is None and m['effort']=='high'
            t=grade(dest[0],task)
            v=interpret(dest[0],dict(task=task,tests=t))
            # Heuristic for sustained exact repetition, including invisible generated IDs.
            repeats=[w for w in range(1,257) if any(tokens[i-w:i]==tokens[i:i+w]==tokens[i+w:i+2*w]
                       for i in range(w,len(tokens)-2*w+1) if tokens[i]==tokens[i-w] and tokens[i]==tokens[i+w])]
            vals=dict(k=k,task=task,runs=len(dest),tokens=len(tokens),sha256=hashlib.sha256(text).hexdigest(),
                      score=sum(t.values()),missed=' '.join(k for k in t if not t[k]),review=v['score'],
                      missed_review=' '.join(v['missed']),largest_threefold_period=max(repeats,default=0))
            print(k,task,len(dest),vals['score'],v['score'],v['missed'],vals['largest_threefold_period'])
            rows.append(vals)
    if not old:write('quality.csv',rows)
if __name__=='__main__':evaluate('--archive' in sys.argv)
