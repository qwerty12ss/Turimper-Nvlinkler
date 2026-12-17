from pathlib import Path
import hashlib
def variants(gate):
    data=[]
    for f in (2,4):
        for kind in (0,1):
            for warp in ((1,2,4) if gate else (1,2,4,8)):
                for unroll in (4,8):
                    mode=2 if gate else 5
                    key=f*10000+kind*1000+warp*100+unroll*10+mode
                    data.append((key,f,kind,warp,unroll,mode))
                if kind==0 and warp in (2,4):
                    for mode in (0,8):
                        key=f*10000+kind*1000+warp*100+40+mode
                        data.append((key,f,kind,warp,4,mode))
    assert len(set(a[0] for a in data))==len(data)
    return data
def write():
    m=Path('mem.cu').read_text()
    h=m[:m.index('template<int Mode>\n__device__ __forceinline__ uint4 load_scales')]
    h+=m[m.index('struct alignas(16) Task'):m.index('__global__ void order64')]
    h+=m[m.index('using U=unsigned;'):m.index('template<bool FP4')]
    h+=Path('narrow_template.cuh').read_text()
    for gate in (True,False):
        sym='w13x' if gate else 'w2x'
        name='split' if gate else 'which'
        start=m.index(f'extern "C" int {sym}')
        h+=m[start:m.index(f' switch({name})',start)]
        if gate:h+=' if(y8!=y4)return cudaErrorInvalidValue;\n'
        h+=f' switch({name})'+'{\n'
        for key,f,kind,w,u,mode in variants(gate):
            block=32*w*(4 if gate else 1)
            assert block<=512
            grid=64*(8 if gate else 32)*f//w
            h+=f'   case {key}: narrow<{str(gate).lower()},{f},{kind},{w},{u},{mode}><<<{grid},{block},0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,'
            h+=('nullptr,y8' if gate else 'prob,y')+'); break;\n'
        h+='   default:return cudaErrorInvalidValue;\n }\n return cudaPeekAtLastError();\n}\n'
    Path('narrow.cu').write_text(h)
    print(hashlib.sha256(h.encode()).hexdigest())
if __name__=='__main__':write()
