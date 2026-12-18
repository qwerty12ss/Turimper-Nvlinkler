"""Conservative end-to-end gate for a new sparse selector."""
run('experiments/long/profile_choice.py')
def candidate_sparse(speeds):
    # Compare complete vector loads at production shapes, not a few query rows.
    # Require at least 5% median gain and no loss at any measured length in the band.
    import statistics
    for start in [4096,8192,16384,32768,65536,131072,196608]:
        entries=[r['us'] for r in speeds if r['n']>=start]
        def gains(mode):
            return [x[-1]/x[mode] for x in entries]
        choices=[j for j in range(4) if min(gains(j))>=1 and statistics.median(gains(j))>=1.05]
        if choices:
            return start,max(choices,key=lambda j:statistics.median(gains(j)))
    return None

winner=candidate_sparse(sparse_times)
print('proposed selector',winner,flush=True)
if winner:
    minimum,new_mode=winner
    trial=[(130560,4096,False),(130560,4096,True),(130560,5120,True),(130560,6144,True),(261632,4096,True),(261632,6144,True)]
    selector_bench=try_kernel(session,'selector_bench',lambda n:new_mode if n>=minimum else None,trial)
