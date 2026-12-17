"""Aggregate paired evidence separately from timing. No prompt, weights or tensor files in artifacts."""
from pathlib import Path
import json,csv,os,sys,collections,shutil
import states
from stage import U,raw,F
sys.path.insert(0,str(U))
import kl
def read(p):return list(map(json.loads,p.read_text().splitlines()))
def save(dest,rows):
    if not rows:return
    with open(dest,'w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n');out.writeheader();out.writerows(rows)
def analyze():
    clean=[];groups=collections.defaultdict(list);cross=[]
    for p in sorted((U/'results').glob('*/done')):
        rows=read(p.parent/'results.jsonl')
        for r in rows:
            cols='tag pp20_request phase prompt cached chunks image_tokens generated prefill_s prefill_uncached_tps ttft_s server_ttft_s queue_s server_render_s engine_inference_s server_e2e_s local_tokenize_s client_json_s headers_s first_sse_s visible_s wall_s decode_s decode_tps window_ms windows accepted drafted accepted_pct prefix_hits prefix_queries mm_hits mm_queries preemptions mismatch answer_ok prompt_ids_equal cache_safe stopped id_hash text_hash'.split()
            clean.append({k:r[k] for k in cols})
            if r['phase']=='audit':
                groups[r['prompt'],r['cached']].append(r)
        if all(r['phase']=='audit' for r in rows) and len(rows)==2:
            cross.append(kl.compare(rows[0]['tag'],rows[1]['tag']))
    save(F/'data/requests.csv',clean)
    checks=[]
    for k,g in sorted(groups.items()):
        g.sort(key=lambda r:('m0-' not in r['tag'] and 'p0-' not in r['tag'],r['tag']))
        if len(g)>=2:
            for a in g[1:]:checks.append(kl.compare(g[0]['tag'],a['tag']))
    save(F/'data/logits.csv',checks+cross)
    print('requests',len(clean),'KL same cache',len(checks),'cold vs warm',len(cross))
    for c in checks+cross:
        if c['positions']!=c['same_bits'] or c['bad_argmax'] or c['positions']!=c['n'] or c['positions']!=c['m']:print('MISMATCH',c)
def paired(a,b):
    p,q=(read(U/'results'/name/'results.jsonl') for name in (a,b))
    assert len(p)==len(q)==2
    for x,y in zip(p,q):
        r=kl.compare(x['tag'],y['tag'])
        assert r['n']==r['m']==r['same_bits']==r['positions']==r['common'] and not r['bad_argmax'] and not r['max'],r
    subprocess=[sys.executable,'-B','states.py',a,b]
    import subprocess as sp
    sp.run(subprocess,cwd=F,check=True)
    stats=states.read(raw/p[0]['tag']/'states0.jsonl')
    nchunks=sum('outputs' in r for r in stats)
    assert nchunks==p[0]['chunks'] and len(stats)>100 and sum('gdn_ssm' in r.get('key','') for r in stats)>=30
def release(k):
    assert raw.resolve().parent==Path('/dev/shm') and raw.name.startswith('prefill20-')
    for p in raw.glob(f'anchor?-{k*1024}-*'):
        assert p.is_dir() and not p.is_symlink() and p.parent==raw
        shutil.rmtree(p)
if __name__=='__main__':analyze()
