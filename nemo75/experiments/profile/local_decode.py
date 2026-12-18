run('experiments/profile/elastic_support.py')
m.gather_blocks=0
change(320)
session.ask(fixed_input(session,here,4,3840),32,reuse=False)
m.place(m.prior)
elastic_decode_local=integrated(session,here,save='local_cross',sizes=(3840,),baseline=True)
change(304)
run('experiments/draft/branch_analysis.py')
