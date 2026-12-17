"""Secondary screen only. Compare H17 digests after the direct byte archives were released."""
def screen_n():
    dates=[]
    for i,m in enumerate([1787,3835,3835,1787]):
        trial=U/'results'/f'joinN{i}k128m{m}'
        if not (trial/'done').exists():return
        dates.append(read(trial/'results.jsonl')[0]['prefill_s'])
    a,b,c,d=dates
    log('N speed',100*((a+d)/(b+c)-1),'gain ms',500*(a+d-b-c))
    if (b+c)<(a+d):
        obs('nk128m3835',128,3835,'audit',2,watch=2)
        paired('finalk128m0','nk128m3835')
safe_run(screen_n)
