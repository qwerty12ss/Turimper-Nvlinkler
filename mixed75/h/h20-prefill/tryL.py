def tryL():
    obs('maskedShadow',128,513,shadow=1)
    txt=(W/'engine.log').read_text(errors='replace')
    flags=re.findall(r'PP20 L [01] \[1064, 1064\] \[0, 0\]',txt)
    if len(flags)!=2:
        log('review activation diagnostics')
        return
    obs('maskedA',128,513)
    obs('maskedBase',128,1)
    for rep,modes in [(1,[251,763]),(2,[763,251])]:
        for m in modes:obs(f'round{rep}k128m{m}',128,m,'clean',2)
safe_run(tryL)
