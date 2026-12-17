"""Install the previously fixed policy after the exploratory requests have finished."""
def activate_policy():
    global F
    original=F
    tmp=Y/'activatePolicy'
    (tmp/'src').mkdir(parents=True)
    s=(F/'src/extras.py').read_text()+'\nimport policy20\npolicy20.enable(pp20)\n'
    (tmp/'src/extras.py').write_text(s)
    shutil.copyfile(F/'src/policy20.py',W/'policy20.py')
    old=(W/'pp20.py').read_bytes()
    assert (F/'src/pp20.py').read_bytes().startswith(old)
    shutil.copyfile(F/'src/pp20.py',W/'pp20.py')
    try:
        F=tmp
        obs('primePolicyk256m1787',256,1787,'clean',1,keep=1)
    finally:
        F=original
        shutil.copyfile(F/'src/extras.py',W/'extras.py')
activate_policy()
