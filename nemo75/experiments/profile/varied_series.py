positions=(.02,.16,.29,.45,.56,.67,.78,.96)
grid=[(n,i,positions[i]) for n in (4096,32768,131072,262144) for i in range(8)]
assorted=varied(session,'assorted',grid,limit=768,trials=1)
