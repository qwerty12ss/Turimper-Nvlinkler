"""Validate completed APC probes against uncached B, including actual scheduler grids."""
from pathlib import Path
import argparse, json, os
from compare import compare
os.umask(0o077)
here=Path(__file__).resolve().parent

def verify(out,mode):
    raw=json.loads((out/'metrics.json').read_text())
    assert raw['complete'] and len(raw['rows'])==raw['planned']
    reference=here/'baseAB'/'2B_cold'
    refmeta=next(r for r in json.loads((reference.parent/'metrics.json').read_text())['rows'] if r['case']==reference.name)
    report=[]
    for row in raw['rows']:
        case=row['case']
        folder=out/case
        assert all(row[k] for k in ('stopped','flags_verified','verified138','cache_safe','usage_ok','prompt_ids_equal','answer_ok','logits')),case
        assert not row['preemptions']
        item=dict(case=case,cached=row['cached'],output_ids=row['received'],uncached=row['uncached'])
        if mode is not None:
            events=list(map(json.loads,(folder/'scheduler.jsonl').read_text().splitlines()))
            [lookup]=[e for e in events if e['event']=='lookup']
            assert lookup['mode']==mode and lookup['local']==row['cached'],(case,lookup)
            assert lookup['scoped']==(mode=='2'),(case,lookup)
            chunks=[e for e in events if e['event']=='prefill']
            assert len(chunks)==row['chunks'],(case,len(chunks),row['chunks'])
            pos=row['cached']
            for e in chunks:
                assert e['start']==pos and e['junction']==lookup['selected'] and e['total']==row['prompt'],(case,e,pos)
                pos+=e['length']
            assert pos==row['prompt']
            grid=[e['length'] for e in chunks]
            item.update(lookup=lookup,grid=grid)
            print(case,'cached',row['cached'],'junction',lookup['original'],'->',lookup['selected'],'grid',grid[-3:])
            if case.endswith('_add'):
                assert row['cached']==124416 and grid==[4608,2304,781],case
            if row['images']==2 and case.endswith(('_warm','_again')):
                assert row['cached']==131328 and grid==[781],case
        if row['images']==2:
            assert refmeta['prompt_sha']==row['prompt_sha']
            item['comparison']=compare(reference,folder)
            comp=item['comparison']
            assert comp['same_logits'] and comp['first_diff_zero_based'] is None and comp['width']==248320,comp
            assert comp['left_n']==comp['right_n']==79 and comp['first_kl_lr']==0 and row['text_sha']==refmeta['text_sha']
        report.append(item)
    target=out/'verified.json'
    target.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('PASS',out.name,'all IF cases match uncached B, 79 IDs, 248320 first logits')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=['0','1','2','3'])
    a=p.parse_args()
    verify(a.out.resolve(),a.mode)
