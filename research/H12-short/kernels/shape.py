"""Grid quota with a stride loop over any remaining same-format tasks. Counts never capped."""
from campaign import *
import campaign as C
from gen_shape import variants

def main(out):
    init_campaign(out)
    lib=ct.CDLL(str(BASE/'shape.so'))
    orig13,orig2=C.united,B.m2
    gate=op(lib,'scheduled13',[P]*3+[I]+[P]*9+[I,P])
    down=op(lib,'scheduled2',[P]*3+[I]+[P]*8+[I,P])
    C.united=lambda *args: (gate if args[-2]>=1000000 else orig13)(*args)
    B.m2=lambda *args: (down if args[-2]>=1000000 else orig2)(*args)
    base=Step()
    candidates=[base]+[Step(f'w13_e{e}_g{g}_t{t}',merged=k) for k,e,g,t in variants(True)]
    candidates.extend(Step(f'w2_e{e}_g{g}_t{t}',mix2=k) for k,e,g,t in variants(False))
    edges(candidates,out)
    order,by=screen(candidates,out,rounds=9)
    best13=next(v for v in order if v.merged>=1000000)
    best2=next(v for v in order if v.mix2>=1000000)
    combo=Step('best_both',mix2=best2.mix2,merged=best13.merged)
    short=[base,best13,best2,combo]
    for v in order[:2]:
        if v not in short:short.append(v)
    # The joint combination must be audited on boundary counts too.
    (out/'combo').mkdir()
    edges([base,combo],out/'combo')
    final(short,out)
if __name__=='__main__':main(Path(sys.argv[1]))
