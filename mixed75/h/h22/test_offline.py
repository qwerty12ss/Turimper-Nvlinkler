from offline import *
from test_fit import synthetic
f=Frozen()
x=synthetic(f)
for bits in [1,2,4,6,7]:
 a=Learner(f,bits)
 z=score(f,{},a,x)
 assert z['dkd']==z['dce']==z['moved']==z['delta']==0,z
 a.fit(x)
 b=score(f,{},a,x)
 print(bits,b['moved'],b['dce'],b['dkd'])
