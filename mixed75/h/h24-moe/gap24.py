exec(open('crit24.py').read().split('d={m:')[0].replace('    data=[]','''    ev=ev[np.argsort(ev[:,1])]
    gap=np.maximum(0,ev[1:,1]-np.maximum.accumulate(ev[:-1,2]))
    total=np.bincount(ev[1:,0],weights=gap/1e6)
    print(m,[(int(total[i]),table[i]['kernel'][:22]) for i in np.argsort(-total)[:9]])
    data=[]'''))
for m in (18171,24001,24007,24013):path(m,1)
