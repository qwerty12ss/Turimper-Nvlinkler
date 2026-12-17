"""Align row fingerprints from unequal chunks by logical position and TP shard."""
import json,sys,os
from pathlib import Path
from compare import traces
os.umask(0o077)

def load_run(folder):
    result={}; states={}; steps={}
    for rank in [0,1]:
        data,errors,missing=traces(folder/f'rank{rank}.jsonl')
        if not data or errors or missing:raise ValueError((folder,rank,len(data),errors,missing))
        for (tail,layer,key),r in data.items():
            n=r['actual']
            steps[tail]=n
            start=132109-tail
            if 'rows' in r and key!='input_ids':
                # Sharded tensors have start>0 on rank 1. Match shards only if
                # corresponding rows belong to the same rank OR the tensor is
                # reconstructed globally, never compare unrelated local rows.
                if key in ('hidden_in','hidden_out','mlp_out_shard','injection') and r['sp']:
                    who='joined'
                else:who=rank
                k=(who,layer,key)
                result.setdefault(k,[]).append((start+r['start'],bytes.fromhex(r['rows'])))
            elif key.startswith(('pre_','post_')) or key=='ngram_context':
                boundary=start+(n if key.startswith('post_') else 0)
                states[(rank,boundary,layer,key)]=r['sha']
    def merge(slices):
        ordered=sorted(slices)
        start=ordered[0][0]
        offset=start
        for pos,buf in ordered:
            if pos!=offset:raise ValueError(f'gap {pos} instead of {offset}')
            offset+=len(buf)//8
        return start,b''.join(b for p,b in ordered)
    return {k:merge(parts) for k,parts in result.items()},states,steps

def compare_runs(left,right):
    a,x,u=load_run(left); b,y,v=load_run(right)
    common=list(k for k in x if k in y)
    states={}
    for k in common:
        t=states.setdefault(k[1],dict(matched=0,different=0,first=None))
        if x[k]==y[k]:t['matched']+=1
        else:
            t['different']+=1
            if not t['first']:t['first']=k
    rows=[]
    for k,(sa,ha) in a.items():
        if k not in b:continue
        sb,hb=b[k]
        lo=max(sa,sb);hi=min(sa+len(ha)//8,sb+len(hb)//8)
        if hi<=lo:continue
        lhs=ha[(lo-sa)*8:(hi-sa)*8];rhs=hb[(lo-sb)*8:(hi-sb)*8]
        first=next((lo+i//8 for i in range(0,len(lhs),8) if lhs[i:i+8]!=rhs[i:i+8]),None) if lhs!=rhs else None
        rows.append(dict(rank=k[0],layer=k[1],key=k[2],lo=lo,hi=hi,first_diff=first))
    return dict(left=left.name,right=right.name,steps=[u,v],states=states,activations=rows)
if __name__=='__main__':
    a,b=map(Path,sys.argv[1:3])
    data=compare_runs(a,b)
    print(data['steps'],data['states'])
    for row in data['activations']:
        if row['layer']==0:print(row)
    target=a.parent/f'{a.name}-{b.name}-alignment.json'
    target.write_text(json.dumps(data,indent=2)+'\n')
