from pathlib import Path
import hashlib
def variants(gate):
    work=[(e,1,0) for e in (24,32,36,40,44,48,56,64)]
    for e in (40,64):
        for g in (1,2,4,8):
            for twist in (0,1):
                if (e,g,twist) not in work:work.append((e,g,twist))
        if not gate and e==64:work.extend(((64,16,0),(64,16,1)))
    for e,g,t in work:
        assert e%g==0
        yield 1000000+1000*e+10*g+t,e,g,t
def build():
    m=Path('merge.cu').read_text()
    n=Path('mem.cu').read_text()
    a=m[:m.index('template<int M,int Lay,int Filter>')]
    h=m[m.index('template<int M,int Lay,int Filter>'):m.index('template<int M,int Lay,int Filter>',m.index('template<int M,int Lay,int Filter>')+3)]
    h=h.replace('template<int M,int Lay,int Filter>','template<int E,int Group,int Twist>').replace('void merge13(','void shape13(')
    h=h.replace(' int idx=blockIdx.x/4;\n if(idx>=*count)return;',r''' constexpr int M=0,Lay=0,Filter=0;
 const int first=(blockIdx.x/(4*Group))*Group+(blockIdx.x%Group);
 const int total=*count;
 const int base_tile=(blockIdx.x/Group)%4;
 #pragma unroll 1
 for(int idx=first;idx<total;idx+=E){
 const int stripe=(base_tile+(Twist?3*idx:0))&3;''')
    h=h.replace('blockIdx.x%4','stripe')
    h=h.rstrip()[:-1]+'''   if constexpr(E<64){if(idx+E<total)__syncthreads();}
 }
}
'''
    b=n[n.index('// A row'):n.index('extern "C" int w13x')]
    b=b.replace('template<int WARP,int S,int Mode>','template<int E,int Group,int Twist>').replace('void mix2(','void shape2(')
    b=b.replace(' constexpr int THREADS=32*WARP;', ' constexpr int WARP=2,S=1,Mode=5;\n constexpr int THREADS=32*WARP;')
    b=b.replace(' int i=blockIdx.x/NT;\n if(i>=*count)return;',r''' const int first=(blockIdx.x/(NT*Group))*Group+(blockIdx.x%Group);
 const int total=*count;
 const int base_tile=(blockIdx.x/Group)%NT;
 #pragma unroll 1
 for(int i=first;i<total;i+=E){
 const int stripe=(base_tile+(Twist?7*i:0))&(NT-1);''')
    b=b.replace('blockIdx.x%NT*WARP','stripe*WARP')
    b=b.rstrip()[:-1]+' }\n}\n'
    assert 'if(idx>=*count)' not in h and 'if(i>=*count)' not in b
    a+=h+b
    a+=r'''
extern "C" int scheduled13(const Task*tasks,const int*count,const int*mapped,int off,
 const U*X,const U*W8,const unsigned short*s8,const U*W4,const unsigned short*s4,const float*glob,
 half*act,half*raw,const half*table,int key,cudaStream_t stream){
#define PICK(k,e,g,t) case k:shape13<e,g,t><<<4*e,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,act,raw,table);break
 switch(key){
'''
    for args in variants(True):a+='    PICK('+','.join(map(str,args))+');\n'
    a+=r'''    default:return cudaErrorInvalidValue;
 }
#undef PICK
 return cudaPeekAtLastError();
}
extern "C" int scheduled2(const Task*tasks,const int*count,const int*mapped,int off,
 const U*X,const U*W8,const unsigned short*s8,const U*W4,const unsigned short*s4,const float*glob,
 const float*prob,half*y,int key,cudaStream_t stream){
#define PICK(k,e,g,t) case k:shape2<e,g,t><<<16*e,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,prob,y);break
 switch(key){
'''
    for args in variants(False):a+='    PICK('+','.join(map(str,args))+');\n'
    a+=r'''    default:return cudaErrorInvalidValue;
 }
#undef PICK
 return cudaPeekAtLastError();
}
'''
    return a
if __name__=='__main__':
    a=build()
    Path('shape.cu').write_text(a)
    print(hashlib.sha256(a.encode()).hexdigest())
