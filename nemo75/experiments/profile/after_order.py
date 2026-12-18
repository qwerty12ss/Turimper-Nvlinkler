# Extra calibration-independent passes. Warm means identical input, with full regeneration.
run('experiments/long/seed_patch.py')
short_after=holdout(session,here,'general1337',sizes=(1337,),limit=256,control=False,repeat=2)
medium_after=holdout(session,here,'general2048',sizes=(2048,),limit=256,control=False,repeat=2)
run('experiments/long/share.py')
run('experiments/long/halves.py')
run('experiments/profile/order_final.py')
