"""Generate compact final evidence while the lab dumps exist."""
import os,collections,csv,hashlib,sys,json
from pathlib import Path
from diagnose import F,raw,U,kl,save
from states import read
import boundary
def checks(k,m):
    fields=[];logit=[];handoff=[];hashes=[];rep=[]
    tags=[f'finalk{k}m0',f'finalk{k}m{m}',f'finalagaink{k}m{m}']
    if not all((U/'results'/p/'done').exists() for p in tags):return fields,logit,handoff,hashes,rep
    files=[sorted(raw.glob(tag+'-0*')) for tag in tags]
    for j,(a,b) in enumerate(files):
        values=boundary.diff(a,b)
        assert not any(v[5] or v[7] for v in values)
        handoff+=values
        logit.append(kl.compare(a.name,b.name))
        for rank in [0,1]:
            for block in (a,b):
                vals=read(block/f'states{rank}.jsonl')
                assert vals[-1]['done'] and not any('error' in r for r in vals)
                h=hashlib.sha256();n=0;direct=0;tensors=0
                for r in vals:
                    if 'key' not in r:continue
                    value=[r[t] for t in ('chunk','key','shape','dtype','sha')]
                    h.update(json.dumps(value,separators=(',',':')).encode()+b'\n')
                    n+=r['size'];direct+=r['size'] if r['direct'] else 0;tensors+=1
                hashes.append(dict(size_k=k,path=block.name,rank=rank,tensors=tensors,bytes=n,direct=direct,root_sha256=h.hexdigest()))
    for v in [0,1]:
        a,b,c=[r[v].name for r in files]
        for x,y in [(a,b),(a,c),(b,c)]:logit.append(kl.compare(x,y))
        for r in [0,1]:
            group=[h for h in hashes if h['rank']==r and h['path'] in [a,b,c]]
            assert len(group)==3 and len(set(h['root_sha256'] for h in group))==1
    for new in tags[1:]:
        data=list(csv.DictReader((F/'data'/f'{tags[0]}-vs-{new}.csv').open()))
        assert data and all(int(r['byte_errors'])==int(r['hash_errors'])==0 for r in data)
        fields+=data
    for t in logit:
        assert t['same_bits']==t['positions']==t['n']==t['m']==t['common']
        assert not (t['bad_argmax'] or t['max'] or t['changed_logits'])
    s=dict(size_k=k,base=tags[0],mode=m,comparisons=len(logit),vocab=248320,token_vectors=sum(r['positions'] for r in logit),
           kld_max=max(r['max'] for r in logit),tensors=sum(int(r['tensors']) for r in fields),
           bytes=sum(int(r['bytes']) for r in fields),direct=sum(int(r['direct_bytes']) for r in fields),
           byte_errors=sum(int(r['byte_errors']) for r in fields),hash_errors=sum(int(r['hash_errors']) for r in fields),
           last_chunk_per_rank=sum(v[4] for v in handoff if v[0]==files[0][0].name and v[2]==0))
    print(s);rep.append(s)
    return fields,logit,handoff,hashes,rep
def main(m):
    totals=[[] for _ in range(5)]
    for k in [128,256,512]:
        for arr,res in zip(totals,checks(k,m)):arr.extend(res)
    for i,name in enumerate(['fields','vocab','handoff','fingerprints','proof']):
        if i==2:
            with open(F/'data/handoff.csv','w') as f:
                out=csv.writer(f,lineterminator='\n');out.writerow(['cold','warm','rank','field','tensors','different_shape','comparable_bytes','different_hash']);out.writerows(totals[i])
        else:save(F/'data'/f'{name}.csv',totals[i])
if __name__=='__main__':main(int(sys.argv[1]))
