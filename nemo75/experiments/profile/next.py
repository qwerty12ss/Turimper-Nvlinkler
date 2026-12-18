run('experiments/draft/split_draft.py')
run('experiments/profile/elastic_support.py')
run('experiments/long/continuation.py')
run('experiments/draft/reassign.py')
run('experiments/draft/adaptive.py')
session.auto_slots=(320,312)
m.gather_blocks=0
session.ask(fixed_input(session,here,4,3840),32,reuse=False)
m.place(m.prior)
assert m.resident_average==320
long_reuse=evaluate_long(session,'continuation',control=True)
assert m.resident_average==304
warm_suite(session,docs,'after_continuation',96)
print("after contraction",m.resident_average,flush=True)
assert m.resident_average==320
session.auto_slots=None
change(312)
text=fixed_input(session,here,0,3840)
ref=session.ask(text,384,reuse=True)
split_trials(session,text,384,ref,"split4")
adaptive_rows=run_adaptive()
reset_spec(width=3,boost=128,period=0,tail=16)
budget_rows=compare_budget(m,session)
run('experiments/profile/compact_work.py')
