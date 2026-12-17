finalmask=1787
exec(compile((F/'reuse.py').read_text(),'reuse.py','exec'),globals())
def finalcycle(k,m):
    cleanpair(k,m,3,k==256)
    exam(k,m,prefix='final',repeat=True)
    release(k)
    cleanpair(k,m,4,k!=256)
    safe_run(lambda:reuse(k,m))
for k in (128,256,512):
    if not safe_run(lambda:finalcycle(k,finalmask)):break
else:
    safe_run(lambda:monitor(128,finalmask))
