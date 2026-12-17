"""Run two pure policy functions from the measured source tree on CPU.
No vLLM imports, GPU calls, model changes or hidden activations.
This checks permitted checkpoint positions, not actual GPU state histories.
"""
from pathlib import Path
import ast, json, statistics, csv
HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]/'qwen4-35b-sm75-tp2-20261204/performance/tp2-H11-H11K-engine-1216'
SRC=LAB/'.build/site/vllm/v1/core'
RUN=HERE/'run-20261216-022339'
BLOCK=2304
class MambaSpec:
    block_size=BLOCK

def policy(file,which,cls=None):
    nodes=ast.parse((SRC/file).read_text()).body
    if cls:
        nodes=next(n for n in nodes if isinstance(n,ast.ClassDef) and n.name==cls).body
    fn=next(n for n in nodes if isinstance(n,ast.FunctionDef) and n.name==which)
    fn.decorator_list=[]
    env={'MambaSpec':MambaSpec}
    exec('from __future__ import annotations\n'+ast.unparse(fn),env)
    return env[which]

replay=policy('kv_cache_coordinator.py','replay_boundaries')
reachable=policy('single_type_kv_cache_manager.py','reachable_block_mask','MambaManager')
def checkpoints(n,junction=0,interval=0):
    bounds=(*replay(n,BLOCK,False),junction)
    mask=reachable(None,0,n//BLOCK,BLOCK,MambaSpec(),False,
                   retention_interval=interval,reachable_boundaries=tuple(b for b in bounds if b))
    return [(i+1)*BLOCK for i,x in enumerate(mask) if x]

def main():
    report=json.loads((RUN/'metrics.json').read_text())
    rows={r['case']:r for r in report['rows']}
    raw=list(csv.DictReader((RUN/'metrics.csv').open()))
    assert report['complete'] and len(rows)==len(raw)==11
    for entry,r in zip(raw,rows.values(),strict=True):
        assert r['prompt_ids_equal'] and r['flags_verified'] and r['preemptions']==0
        assert entry['case']==r['case']
        for k in ('local_count','ttft_s','prefix_hits','engine_cached','safe_prefix_upper'):
            assert float(entry[k])==r[k]
        if r['case']=='cancel':
            assert r['closed_early'] and not r['abort_observed']
        else:
            assert r['usage_ok'] and r['answer_ok'] and r['cache_safe'] and r['stopped']
            assert r['prefix_hits']==r['engine_cached']==r['cached']==int(entry['cached'])
            assert r['cached']%BLOCK==0 and r['cached']<=r['safe_prefix_upper']
    for case in ('repeat','isolated','repeat_isolated'):
        assert rows[case]['all_output_ids_match_first'] and rows[case]['answer_matches_first']
    assert not rows['high_again']['all_output_ids_match_first'] and not rows['high_again']['answer_matches_first']
    for case in ('cold','repeat','edit'):
        assert checkpoints(rows[case]['local_count'])==[129024]
    j=rows['replace']['safe_prefix_upper']//BLOCK*BLOCK
    assert j==124416 and j not in checkpoints(rows['edit']['local_count'])
    assert rows['replace']['cached']==0
    assert checkpoints(rows['replace']['local_count'],junction=j)==[124416,129024]
    assert rows['add']['cached']==124416
    assert checkpoints(rows['add']['local_count'])==[131328]
    print('H11K checkpoint masks in vLLM sources, default and hypothetical interval')
    for scenario,junction,interval in [('cold',0,0),('edit',0,0),('replace',j,0),('add',0,0),('cold',0,41472)]:
        print(scenario,'junction',junction,'interval',interval,checkpoints(rows[scenario]['local_count'],junction,interval))
    for a,b in [('cold','repeat'),('isolated','repeat_isolated')]:
        print(a,b,'TTFT ratio',rows[a]['ttft_s']/rows[b]['ttft_s'])
    print('PASS 11 inputs, 10 complete, 1 SSE close')
if __name__=='__main__':main()
