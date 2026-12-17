"""Translate the CPU model to copy offsets. No model parameters or prompt content."""
import random,sys
from pathlib import Path
from layout import data, restore_plan
for r in [0,1]:
    rng=random.Random(15+r)
    views=data(Path(sys.argv[1]),r)
    with Path(f'copy{r}.txt').open('w') as f:
        for steps in [0,7,30,128]:
            for l,start,n,seed,base,ext,ids in views:
                live=list(seed)
                miss=sorted(set(ids)-set(live))
                for _ in range(steps):
                    i,k=rng.randrange(n),rng.randrange(len(miss))
                    live[i],miss[k]=miss[k],live[i]
                binding={e:start+i for i,e in enumerate(live)}
                binding.update(zip(miss,ext))
                assert ext==list(range(ext[0],ext[0]+len(ext)))
                plan=restore_plan(binding,dict(enumerate(seed,start)))
                print(ext[0],len(ext),len(plan),*sum((list(x) for x in plan),[]),file=f)
