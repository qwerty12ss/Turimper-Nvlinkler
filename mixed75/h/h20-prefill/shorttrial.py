"""Run only after tests/short.py passes on both Colorful GPUs. First call uses the 512K prefix."""
def shortcycle(k,fresh):
    if fresh:obs(f'pcoldk{k}m9979',k,9979,'clean',3)
    obs(f'pshadowk{k}m9979',k,9979,'clean',1,shadow=1,keep=1)
    import re
    hits=re.findall(r'PP20 P ([01]) (\d+) (\d+) (\d+) (\d+)',(W/'engine.log').read_text(errors='replace'))
    assert len(hits)>=2 and {h[0] for h in hits[-2:]}=={'0','1'} and all(h[1:]==(str({128:2048,256:1792,512:1280}[k]),'30','30','0') for h in hits[-2:]),hits[-2:]
    if not fresh:obs(f"pcoldk{k}m9979",k,9979,"clean",3)
    seq=[0,9979,9979,0,9979,0,0,9979]*3
    if k==256:seq=seq[::-1]
    env['M2_SEQ']=','.join(str(v) for v in seq)
    try:
        data=obs(f'pwarmk{k}m9979',k,9979,'clean',len(seq),keep=1)
        assert [x['pp20_request'] for x in data]==seq
    finally:
        env.pop('M2_SEQ',None)
    for rank in [0,1]:
        (raw/f'anchor{rank}-{1024*k}-{1024*k}').mkdir(exist_ok=True)
    tag=f'ptailk{k}m0'
    a=obs(tag,k,0,'audit',1,watch=1,keep=1)[0]
    coldcontrol=read(U/'results'/f'finalk{k}m0/results.jsonl')[1]
    compare(coldcontrol,a)
    for p in ['ptail','ptailagain']:
        b=obs(f'{p}k{k}m9979',k,9979,'audit',1,watch=2,keep=1)[0]
        compare(a,b)
        subprocess.run([sys.executable,'-B','states.py',tag,f'{p}k{k}m9979'],cwd=F,check=True)
    release(k)
def psuite():
    shutil.copyfile(F/'validate/collect.py',U/'collect.py')
    for k in (512,128,256):shortcycle(k,k!=512)
safe_run(psuite)
