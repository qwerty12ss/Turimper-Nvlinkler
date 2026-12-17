from campaign4 import *
from gen_stride13 import variants
def main(out):
    begin(out)
    lib=ct.CDLL(str(BASE/'stride13.so'))
    p13=choice13(lib,'stride13_call')
    ref=C.united
    C.united=lambda *args: (ref if args[-2]==100 else p13)(*args)
    candidates=[CONTROL]
    for key,f,k,u,m,l,s in variants():
        candidates.append(Step(f'n{64//f}_k{k}_u{u}_cache{m}_l{l}_s{s}',merged=key,grouped=41610))
    contest(out,candidates,C.launch,lambda v:(v.merged//10000)%10)
if __name__=='__main__':main(Path(sys.argv[1]))
