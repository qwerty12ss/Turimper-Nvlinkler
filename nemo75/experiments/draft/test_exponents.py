import torch
from decode.exponents import encode,restore
for n in (1,9,4096):
    for lo,hi in ((119,123),(120,121),(0,256)):
        a=torch.randint(lo,hi,(n,256),dtype=torch.uint8)
        for frac in [0,.5,1.]:
            b=a.clone()
            b[:int(n*frac),8]=0
            c=encode(b)
            assert torch.equal(b,restore(c,b.shape))
print("exponents ok")
