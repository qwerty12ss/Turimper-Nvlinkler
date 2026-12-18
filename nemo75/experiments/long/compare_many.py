warm_suite(session,docs,'manywarm',96)
cross=integrated(session,here,save='many4k',sizes=(3840,),baseline=True)
rp=Replay(session,here,262144)
a262=rp.sweep('multi262',weights=(.03125,0,.03125))
assert rp.direct=='308f7ba34cfbf3389aa177ede611a784271add44f211e3a532e437b377c416d5'
after=trace_live(rp,'aftermany')
compare_gaps(rp,'gapsmany',2)

run('experiments/long/overlap.py')
