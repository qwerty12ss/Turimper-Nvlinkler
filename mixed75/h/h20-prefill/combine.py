exec(compile((F/'confirm.py').read_text(),'confirm.py','exec'),globals())
def joint(m,other=None):
    obs(f'complete128m{m}',128,m,'clean',2)
    if other:obs(f'complete128m{other}',128,other,'clean',2)
def first(m):
    exam(128,m,'test',ref='checkk128m0',repeat=True)
    release(128)
    cleanpair(128,m,1,False)
    cleanpair(128,m,2,True)
