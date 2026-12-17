"""One-time installation on an already loaded research instance, without recreating the GPU state."""
def bootstrap20():
    global F
    original=F
    tmp=Y/'activate'
    (tmp/'src').mkdir(parents=True)
    s=(F/'src/extras.py').read_text()+'\nimport warm20\nwarm20.enable(pp20)\n'
    (tmp/'src/extras.py').write_text(s)
    shutil.copyfile(F/'src/warm20.py',W/'warm20.py')
    old=(W/'pp20.py').read_bytes()
    assert (F/'src/pp20.py').read_bytes().startswith(old)
    shutil.copyfile(F/'src/pp20.py',W/'pp20.py')
    try:
        F=tmp
        obs('primeM2k128m1787',128,1787,'clean',1,keep=1)
    finally:
        F=original
        shutil.copyfile(F/'src/extras.py',W/'extras.py')
bootstrap20()
