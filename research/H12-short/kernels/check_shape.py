import itertools
from gen_shape import variants
for gate in (True,False):
    nt=4 if gate else 16
    for key,e,group,twist in variants(gate):
        for count in range(65):
            all_tiles=[]
            for b in range(nt*e):
                start=b//(nt*group)*group+b%group
                for task in range(start,count,e):
                    stripe=(b//group%nt+(3 if gate else 7)*task*twist)%nt
                    all_tiles.append((task,stripe))
            assert sorted(all_tiles)==list(itertools.product(range(count),range(nt)))
    print('gate',gate,'variants',len(list(variants(gate))),'all 65 counts valid')
