"""Use room available to the 1–2k workload without changing any weights."""
run('experiments/profile/elastic_support.py')
m.gather_blocks=0
session.auto_slots=None
change(304)
run('experiments/long/shape_check.py')
run('experiments/long/equality.py')
run('experiments/long/constant.py')
change(320)
m.place(m.prior)
session.ask(fixed_input(session,here,4,1337),64,reuse=False)
short_rows=short_compare([320,328,336,328,320],'tiny_residency',loops=3,sizes=(768,1024,1337,1536,2048))
change(304)
run('experiments/draft/vector_check.py')
run('experiments/draft/probe.py')
run('experiments/long/wave_bench.py')
