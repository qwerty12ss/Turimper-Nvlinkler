"""Fresh validation of the fixed policy. No branch selection here."""
def confirmation(k):
    prefix='fixed'
    obs(f'{prefix}coldk{k}m18171',k,18171,'clean',3)
    seq=[0,18171,18171,0,18171,0,0,18171]*4
    if k==512:seq=seq[::-1]
    env['M2_SEQ']=','.join(str(v) for v in seq)
    try:
        g=obs(f'{prefix}warmk{k}m18171',k,18171,'clean',len(seq),keep=1)
        assert [x['pp20_request'] for x in g]==seq
    finally:
        env.pop('M2_SEQ',None)
    r=obs(f'{prefix}tailk{k}m18171',k,18171,'audit',1,watch=2,keep=1)[0]
    ctrl=read(U/'results'/f'finalk{k}m0/results.jsonl')[1]
    compare(ctrl,r)
    import states
    for rank in [0,1]:
        def capture(tag):
            d=states.read(raw/tag/f'states{rank}.jsonl')
            assert d[-1]['done'] and not any('error' in b for b in d)
            return [(x['key'],x['sha'],x['shape'],x['dtype']) for x in d if 'key' in x]
        ref=capture(ctrl['tag'])
        rs=capture(r['tag'])
        assert ref==rs and len(ref)>200
        log('fixed hashes',rank,k,len(ref))
def confirm_suite():
    shutil.copyfile(F/'validate/collect.py',U/'collect.py')
    for k in (512,128,256):confirmation(k)
safe_run(confirm_suite)
