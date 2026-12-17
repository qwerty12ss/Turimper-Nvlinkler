"""Combine per-rank diagnostic counters only. No raw tokens required."""
import csv,json
from pathlib import Path
here=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def combine(a,b):
    # Shared fields counted once. Local vocabulary and prediction events summed.
    for field in ('windows','accepted','full7','fit','mode','stopping_token_missing_raw16','histogram','coverage_hits'):
        assert a[field]==b[field],field
    def both(field):return a[field]+b[field]
    w=a['windows']
    miss=w-a['full7']
    raw=a['stopping_token_missing_raw16']
    assert miss==raw+a['stopping_token_in_raw16']
    assert w==both('owned_target_rows')
    assert both('winner_tile_mismatch')==both('no_tile_buffer')==both('inconsistent_accepted')==0
    assert a['coverage_hits']==a['accepted']+a['still_present_in_expanded_row']
    assert miss==both('local_ineligible')+both('local_in_head')+both('local_missing')
    hidden=raw-both('local_missing')-both('local_ineligible')
    assert hidden>=0
    return dict(stage=a['mode'],windows=w,verified_edges=a['accepted'],acceptance_pct=round(100*a['accepted']/(7*w),5),
                full7=a['full7'],stops=miss,not_draftable=both('local_ineligible'),
                absent_in_shortlist=both('local_missing'),in_shortlist_below_raw16=hidden,
                in_raw16_not_a_child=miss-raw,
                still_present_in_expanded_row=a['still_present_in_expanded_row'],
                removed_by_injection=a['removed_by_injection'],terminal_unexpanded=a['last_node_without_frontier'],
                terminal_width4=a['parent_width_4'],terminal_no_children=a['parent_has_no_children'],
                first_edge_missing_raw16=a['missing_by_depth'][0],first_edge_present_raw16=a['present_by_depth'][0],
                available_parent_rows=a['rows'],available_parent_hits=a['coverage_hits'],injected_and_matched=a['injection_hits'],
                forecasts=both('local_forecasts'),forecast_id_later_seen=both('local_forecasts_later_seen'),
                forecast_is_shadow=a['mode']<2,fit_digest=a['fit'])
if __name__=='__main__':
    rows=[]
    for f in sorted((here.parent/'results').glob('*/*-L/draft0.json')):
        folder=f.parent
        if not (folder/'verified.json').is_file():continue
        info=read(folder/'verified.json')
        a,b=[read(folder/f'draft{rank}.json') for rank in [0,1]]
        row=combine(a,b)
        rows.append(dict(run=folder.parent.name,k=info['k'],task=info['task'],**row))
    if rows:
        with (here/'diagnostics.csv').open('w',newline='') as fp:
            writer=csv.DictWriter(fp,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print('wrote',len(rows),'sets of counters')
