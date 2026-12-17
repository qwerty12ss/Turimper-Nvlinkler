"""Check CPU-visible H10 diagnostic invariants, after both TP ranks finish."""
from pathlib import Path
import sys
import json
import numpy as np
from fit import read

def check(folder):
    a,b=[json.loads((folder/f'draft{rank}.json').read_text()) for rank in [0,1]]
    rows=read(folder/'draft_fit.npy')
    for key in a:
        if key.startswith('local_') or key in ('rank','confirmed_swaps','owned_target_rows'):continue
        assert a[key]==b[key],(key,a[key],b[key])
    assert a['rank']==0 and b['rank']==1
    assert a['inconsistent_accepted']==a['winner_tile_mismatch']==a['no_tile_buffer']==0
    w=a['windows']
    assert 0<w==sum(a['histogram'])==a['owned_target_rows']+b['owned_target_rows']
    assert a['accepted']==sum(i*n for i,n in enumerate(a['histogram']))
    assert a['full7']==a['histogram'][7]
    incomplete=w-a['full7']
    assert incomplete==a['stopping_token_in_raw16']+a['stopping_token_missing_raw16']
    assert sum(a['present_by_depth'])==a['stopping_token_in_raw16']
    assert sum(a['missing_by_depth'])==a['stopping_token_missing_raw16']
    assert incomplete==sum(r['local_ineligible']+r['local_in_head']+r['local_missing'] for r in [a,b])
    assert a['rows']==a['accepted']+incomplete-a['last_node_without_frontier']
    assert a['rows']==len(rows)+a['truncated_rows']
    if not a['truncated_rows']:
        assert int(rows[:,3].sum())==a['accepted']
        assert np.count_nonzero(rows[:,1]>=0)==a['coverage_hits']==a['accepted']+a['still_present_in_expanded_row']
    print(json.dumps(dict(path=folder.name,windows=w,accepted=a['accepted'],expanded_parents=a['rows'],
            head_missing=a['local_missing']+b['local_missing'],forecasts=a['local_forecasts']+b['local_forecasts'],
            seen=a['local_forecasts_later_seen']+b['local_forecasts_later_seen'],digest=a['fit'])))
if __name__=='__main__':
    for s in sys.argv[1:]:check(Path(s))
