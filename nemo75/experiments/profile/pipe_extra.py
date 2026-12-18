variants=[(.2,0,0),(.2,1,1),(.2,2,4),(.2,2,2),(.2,4,2),(.2,8,1),(.2,8,2),(.2,8,4),(.2,16,4)]
extra=pipeline_run(session,'pipex',sizes=(1337,2048,4095),reps=2,variants=variants)
run('experiments/draft/packed_test.py')
