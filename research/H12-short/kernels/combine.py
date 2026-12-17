"""Grouped W2 and sum, selection only on the complete mixed-expert path."""
from campaign import *
from gen_combine import variants

def main(out):
    init_campaign(out,True)
    base=Step()
    candidates=[base]+[Step(f'n{64//f}_w{warp}_s{wide}_p{phase}',grouped=key)
                      for key,f,warp,wide,phase in variants()]
    edges(candidates,out)
    order,by=screen(candidates,out,rounds=9)
    short=[base,order[0],order[1]]
    for f in (2,4):
        top=next(v for v in order if v.grouped//10000==f)
        if top not in short:short.append(top)
    final(short,out)
if __name__=='__main__':main(Path(sys.argv[1]))
