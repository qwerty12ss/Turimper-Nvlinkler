"""Load optional tail mode into our private in-memory instance between requests."""
def load_short():
    global F
    original=F
    tmp=Y/'activateP'
    (tmp/'src').mkdir(parents=True)
    s=(F/'src/extras.py').read_text()+'\nimport short20\nshort20.enable(pp20)\n'
    (tmp/'src/extras.py').write_text(s)
    shutil.copyfile(F/'src/short20.py',W/'short20.py')
    for n in (1280,1792,2048):
        shutil.copyfile(Y/f'short{n}.so',W/f'short{n}.so')
    old=(W/'pp20.py').read_bytes()
    assert (F/'src/pp20.py').read_bytes().startswith(old)
    shutil.copyfile(F/'src/pp20.py',W/'pp20.py')
    try:
        F=tmp
        obs('primePk512m1787',512,1787,'clean',1,keep=1)
    finally:
        F=original
        shutil.copyfile(F/'src/extras.py',W/'extras.py')
load_short()
