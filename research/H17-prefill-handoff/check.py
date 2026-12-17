from pathlib import Path
import numpy as np, json, os, struct, hashlib, csv, sys
assert __debug__
live=Path(os.environ['B'])/'live'
old=Path(os.environ['H17'])
raw=Path((live/'root').read_text().strip())
archive=Path((old/'trace-path').read_text().strip())
rows=[json.loads(line) for p in (live/'results').glob('*/results.jsonl') for line in p.read_text().splitlines()]
assert len(rows)==len(set(r['tag'] for r in rows))==72
def sha(x):return hashlib.sha256(x).hexdigest()
def get(folder,record):
    p=folder/record['tag']
    i=json.loads((p/'ids.json').read_text())
    t=(p/'text').read_bytes()
    assert len(i)==record['generated'] and sha(struct.pack('<%di'%len(i),*i))==record['id_hash'] and sha(t)==record['text_hash']
    return i,t
def first(folder,record,token):
    v=np.load(folder/record['tag']/'first.npy',allow_pickle=False)
    assert v.shape==(1,248320) and v.dtype==np.float16 and np.isfinite(v).all() and int(v.argmax())==token
    return v.tobytes()
table=[]
for k in (128,256,512):
    took=[r for r in rows if r['k']==k]
    prev=list(map(json.loads,(old/'results'/f'new{k}'/'results.jsonl').read_text().splitlines()))[5:7]
    assert len(prev)==2
    r0=next(r for r in took if r['tag'].startswith('bits') and 'p0-' in r['tag'] and r['cached']==0)
    ids,txt=get(raw,r0)
    f=first(raw,r0,ids[0])
    for r in prev:
        assert get(archive,r)==(ids,txt)
        assert f==first(archive,r,ids[0])
    n=k*1024;apc=n//2304*2304
    for r in took:
        assert r['prompt_ids_equal'] is True and r['prompt']==r['local_count']==r['engine_prompt']==n
        assert r['cached']==r['engine_cached']==r['prefix_hits'] and r['cached'] in [0,apc] and r['cache_safe']
        assert r['image_start']==r0['image_start'] and r['images']==1 and r['image_tokens']==1024
        assert r['chunks']==(1 if r['cached'] else {128:29,256:58,512:115}[k])
        assert r['answer_ok'] and r['usage_ok'] and r['stopped'] and not r['mismatch'] and not r['preemptions']
        assert get(raw,r)==(ids,txt)
        if r['phase']=='audit':
            assert f==first(raw,r,ids[0])
    assert sum(r['phase']=='audit' for r in took)==4
    for state in [0,apc]:
        group=[r for r in took if r['cached']==state]
        audits=[r for r in group if r['phase']=='audit']
        assert {r['tag'].split('-')[0][-1] for r in audits}=={'0','3'}
        table.append([k,state,len(group),group[0]['chunks'],sum(r['prompt_ids_equal'] for r in group),len(audits),sha(f),len(ids),len(group)])
        print(*table[-1][:6],sha(f)[:12],len(ids),len(group))
with open('handoff.csv','w') as w:
    data=csv.writer(w,lineterminator='\n');data.writerow(['k','cached','requests','chunks','prompt_ids_matched','first_vectors_checked','first_sha256_fp16','output_length','ids_text_matched']);data.writerows(table)
print('PASS: input ID check, cache boundary, first vectors, direct output bytes and IDs + archived H15/H17')
