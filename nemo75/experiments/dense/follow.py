with guided(session,HISTORY[3]):
    h4=holdout(session,here,'hints4',limit=512,control=False,repeat=1)
run('experiments/profile/documents.py')
run('experiments/dense/evaluate.py')
