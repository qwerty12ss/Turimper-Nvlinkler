"""Entry point via runner.py suite.py on a fresh lab. Fail fast, release the lock after testing."""
def safe_run(fn):
    fn()
    return True

def execute_script(name):
    src=F/name
    exec(compile(src.read_text(),str(src),'exec'),globals())

# Prime both implementations on different salts before the timed trials.
execute_script('confirm.py')
obs('primeH17',128,0)
obs('primeH20',128,1787)
execute_script('finaltest.py')
obs('links14ref',128,0,'timers')
execute_script('sample.py')
execute_script('warmtest.py')
execute_script('shorttrial.py')
execute_script('confirmwarm.py')
