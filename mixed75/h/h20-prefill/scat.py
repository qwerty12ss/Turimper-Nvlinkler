obs('scatshadow',128,472,shadow=1)
checks=re.findall(r'PP20 F [01] \[2240, 1120, (\d+), (\d+)\] \[0, 0, 0, 0\]',(W/'engine.log').read_text(errors='replace'))
if len(checks)==2:
    obs('f1only',128,8)
    obs('f2only',128,16)
    if all(int(z[0])>0 for z in checks):obs('stripe128',128,72)
    if all(int(z[1])>0 for z in checks):obs('mirror128',128,136)
if len(re.findall(r'PP20 K [01] 1680 0 ',(W/'engine.log').read_text(errors='replace')))==2:obs('blas128',128,256)
