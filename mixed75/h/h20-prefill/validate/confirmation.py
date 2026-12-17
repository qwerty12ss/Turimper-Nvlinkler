"""Recompute the final TTFT deltas from individual requests. No GPU or original tensor buffers needed."""
import statistics as st,math,csv,sys
from pathlib import Path
assert __debug__
F=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(F/'src'))
from policy20 import choose
def load(n):return list(csv.DictReader((F/'data'/(n+'.csv')).open()))
def close(x,y):assert abs(float(x)-y)<.00025,(x,y)
details=load('heldout');summary=load('confirmed');states=load('confirmed_state')
vocab=load('confirmed_vocab');log=(F/'data/calls.log').read_text().splitlines()
assert len(details)==96 and len(summary)==len(vocab)==3 and len(states)==6
for k in [128,256,512]:
    m,=[x for x in summary if int(x['size_k'])==k]
    n=int(m['remaining'])
    assert n+int(m['cached'])==k*1024 and int(m['path'])==choose(n)
    v,=[x for x in vocab if f'k{k}m' in x['variant']]
    assert v['n']==v['m']==v['common']==v['positions']==v['same_bits'] and not float(v['max']) and not int(v['bad_argmax'])
    for rank in [0,1]:
        assert f'PP20 policy {rank} 18171 {n} {choose(n)}' in log
        s,=[x for x in states if int(x['size_k'])==k and int(x['rank'])==rank]
        assert s['policy']==v['variant'] and not int(s['errors'])
        h,=[x for x in load('fingerprints') if x['path']==v['ref'] and int(x['rank'])==rank]
        assert s['bytes_hashed']==h['bytes'] and s['fields']==h['tensors']
    samples=[x for x in details if int(x['prompt'])==k*1024]
    assert len(samples)==32 and all(u['cached']==m['cached'] for u in samples)
    ctrl,=[u for u in load('requests') if u['tag']==f'fixedcoldk{k}m18171-000-fox-18']
    assert float(ctrl['prefill_s'])==float(m['cold_s']) and not int(ctrl['cached'])
    assert len(set((x['id_hash'],x['text_hash']) for x in samples+[ctrl]))==1
    for num,name in [(0,'old'),(18171,'new')]:
        sub=[x for x in samples if int(x['pp20_request'])==num]
        assert len(sub)==16
        for metric in ['ttft','visible','wall','prefill']:
            close(m[f'{name}_{metric}_ms'],1000*st.median(float(u[metric+'_s']) for u in sub))
    deltas=[]
    for i in range(0,len(samples),4):
        b=samples[i:i+4]
        assert [x['pp20_request'] for x in b] in [['0','18171','18171','0'],['18171','0','0','18171']]
        deltas.append(500*sum(float(x['ttft_s'])*(1 if int(x['pp20_request']) else -1) for x in b))
    close(m['mean_block_delta_ms'],st.mean(deltas))
    close(m['paired_half_width_95_ms'],2.364625*st.stdev(deltas)/math.sqrt(8))
    print('PASS holdout',k,m['old_ttft_ms'],m['new_ttft_ms'],'ms')
