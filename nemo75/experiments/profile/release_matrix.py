run('experiments/profile/varied_series.py')
run("experiments/long/capacity.py")
run("experiments/long/kernel_candidates.py")
run("experiments/long/blocks.py")
run("experiments/long/evaluate.py")
run('experiments/profile/maps.py')
staged=elastic_cycles(session,'packed_tiers')
for n in [256,1024,1337,2048,3840]:
    h=holdout(session,here,'matrix'+str(n),sizes=(n,),limit=512,control=False,repeat=2)
