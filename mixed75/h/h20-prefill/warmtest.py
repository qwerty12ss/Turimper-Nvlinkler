"""One shared warm prefix per context, three adjacent pairs of ABBA/BAAB."""
exec(compile((F/'warmaudit.py').read_text(),'warmaudit.py','exec'),globals())
def warmorder(k):
    seq=[0,5883,5883,0,5883,0,0,5883]*3
    if k==256:seq=seq[::-1]
    return seq
def m2cycle(k):
    obs(f'entryk{k}m5883',k,5883,'clean',3)
    seq=warmorder(k)
    env['M2_SEQ']=','.join(str(v) for v in seq)
    try:
        data=obs(f'warmk{k}m5883',k,5883,'clean',len(seq),keep=1)
        assert [x['pp20_request'] for x in data]==seq
    finally:
        env.pop('M2_SEQ',None)
def m2suite():
    shutil.copyfile(F/'validate/collect.py',U/'collect.py')
    for k in (128,256,512):
        m2cycle(k)
        audit_tail(k)
safe_run(m2suite)
