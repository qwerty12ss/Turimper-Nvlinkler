"""Recompute the acceptance checks from portable data. Does not require CUDA or tensors."""
from pathlib import Path
import csv,statistics as st,math,sys,re
assert __debug__
D=Path(__file__).resolve().parents[1]
def read(name):return list(csv.DictReader((D/'data'/(name+'.csv')).open()))
proof=read('proof')
allreq=read('requests')
summary=read('pairs')
checks=read('vocab')
keys=read('fingerprints')
fields=read('fields')
edges=read('handoff')
sizes=[128,256,512]
assert [int(r['size_k']) for r in proof]==sizes
for k,p in zip(sizes,proof):
    mark=f'k{k}m'
    def match(rows,column):return [r for r in rows if mark in r[column]]
    req=[r for r in match(allreq,'tag') if r['tag'].startswith(('clean3k','clean4k','final','reuse'))]
    assert len(req)==34 and len(set(r['tag'] for r in req))==34
    ids=set((r['id_hash'],r['text_hash']) for r in req)
    assert len(ids)==1
    for r in req:
        assert int(r['prompt'])==k*1024 and int(r['image_tokens'])==1024
        assert int(r['cached']) in (0,(k*1024//2304)*2304)
        assert r['prompt_ids_equal']==r['stopped']==r['answer_ok']==r['cache_safe']=='True'
        assert not float(r['preemptions']) and not float(r['mismatch'])
    for v in [0,1787]:
        group=[r for r in req if f'{mark}{v}-' in r['tag']]
        warm=[r for r in group if r['tag'].startswith('reuse')]
        assert len(warm)==8 and all(int(r['cached']) for r in warm)
        cache,=[x for x in read('reuse') if int(x['size_k'])==k and int(x['mode'])==v]
        assert abs(st.median(float(x['ttft_s']) for x in warm)-float(cache['ttft_s']))<1e-6
        for is_warm in [False,True]:
            pairs,=[x for x in summary if int(x['size_k'])==k and bool(int(x['cached']))==is_warm]
            data=[x for x in group if x['tag'].startswith('clean') and bool(int(x['cached']))==is_warm]
            assert len(data)==(4 if is_warm else 2)
            for column in ('prefill_s','ttft_s','visible_s','wall_s','decode_tps','accepted_pct'):
                median=st.median(float(x[column]) for x in data)
                assert abs(median-float(pairs[('new_' if v else 'old_')+column]))<1e-6
    logs=match(checks,'ref')
    assert len(logs)==int(p['comparisons'])==9 and int(p['vocab'])==248320
    assert sum(int(x['positions']) for x in logs)==int(p['token_vectors'])
    for row in logs:
        assert row['positions']==row['n']==row['m']==row['common']==row['same_bits']==req[0]['generated']
        for field in ('bad_argmax','changed_ids','changed_logits','max_abs','max','mean','p95'):assert float(row[field])==0
    hashes=match(keys,'path')
    assert len(hashes)==12
    for rank in [0,1]:
        for it in ['-000-','-001-']:
            group=[h for h in hashes if int(h['rank'])==rank and it in h['path']]
            assert len(group)==3 and len(set(h['root_sha256'] for h in group))==1
            assert all(x['direct']==x['bytes'] for x in group)
    verified=match(fields,'ref')
    assert sum(int(x['bytes']) for x in verified)==int(p['bytes'])==int(p['direct'])
    assert sum(int(x['tensors']) for x in verified)==int(p['tensors'])
    assert all(r['bytes']==r['direct_bytes'] and int(r['byte_errors'])==int(r['hash_errors'])==0 for r in verified)
    for h in hashes:
        if 'm0-' in h['path']:continue
        sizes_by_type={r['field']:int(r['tensors']) for r in verified if r['new']==h['path'] and r['rank']==h['rank']}
        assert sum(sizes_by_type.values())==int(h['tensors'])
        assert sizes_by_type['target']==int(next(x['chunks'] for x in req if x['tag']==h['path']))
        assert sizes_by_type['aux']==5*sizes_by_type['target']
        for name in ('raw_embed','positions','input_ids','ngram_context','hidden_states'):
            assert sizes_by_type[name]==sizes_by_type['target']
        for prefix in ('start_','end_'):
            assert sizes_by_type[prefix+'gdn_conv']==sizes_by_type[prefix+'gdn_ssm']==30
            assert sizes_by_type[prefix+'ple_conv']==1
        assert sizes_by_type['end_kv']==sizes_by_type['end_index']>=10 and sizes_by_type['end_ring']==10
    boundary=match(edges,'cold')
    assert sum(int(x['tensors']) for x in boundary)==6*int(p['last_chunk_per_rank'])
    assert all(int(x['different_hash'])==int(x['different_shape'])==0 for x in boundary)
    print('PASS',k,'K',len(req),'requests',p['tensors'],'arrays',p['direct'],'bytes')
