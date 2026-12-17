from pathlib import Path
import hashlib
ref=Path('../../H11-tests/compute/select7.cu')
assert hashlib.sha256(ref.read_bytes()).hexdigest()=='656718f3f36c76a195f17715c6beb3cf5a5389c6068cb55cb4884895c9257e03'
a=ref.read_text()
a=a[:a.index('extern "C"')]
a=a[a.index('#include'):]
a=a.replace('template<int W,bool QUICK,int NORMAL>',r'''
struct alignas(16) Task {int first,local4;unsigned lo,hi;};
__device__ __forceinline__ void cmp_swap(unsigned& a,unsigned& b,int& i,int& j){
  bool swap=(a<b)||(a==b && i>j);
  unsigned v=a;int x=i;
  a=max(a,b);b=min(v,b);i=swap?j:x;j=swap?x:j;
}
template<int W,int Mode,bool Fuse,int Unroll>''').replace('void select7(', 'void select12(')
a=a.replace('const bool* pad) {',r'''const bool* pad,
    const int* fmt,int* logical,int* original, Task* tasks,int* n,int* stats,int fallback){
  constexpr bool QUICK=false;constexpr int NORMAL=0;
  const int t=threadIdx.x, w=t>>5;
  __shared__ unsigned used[2][256], counts[8], sm_id[64];
  __shared__ int first;
  if constexpr(Fuse){used[0][t]=0;used[1][t]=0;if(!t)first=256;}
''')
i=a.index('  #pragma unroll 1')
k=a.index('    float z=__uint_as_float(best-1);',i)
j=a.index('  if(lane<8){',k)
a=a[:i]+r'''  int order[8];
  #pragma unroll
  for(int j=0;j<8;j++)order[j]=j;
  if constexpr(Mode==3){
    // Stable ordering by (decreasing value, increasing local index), 19 comparators.
    #define S(i,j) cmp_swap(keys[i],keys[j],order[i],order[j])
    S(0,2);S(1,3);S(4,6);S(5,7);
    S(0,4);S(1,5);S(2,6);S(3,7);
    S(0,1);S(2,3);S(4,5);S(6,7);
    S(2,4);S(3,5);
    S(1,4);S(3,6);
    S(1,2);S(3,4);S(5,6);
    #undef S
  }
  #pragma unroll Unroll
  for(int k=0;k<8;++k){
    unsigned key;int slot;
    if constexpr(Mode==0){
      key=keys[0];slot=0;
      #pragma unroll
      for(int j=1;j<8;++j)if(keys[j]>key){key=keys[j];slot=j;}
    }else if constexpr(Mode==3){
      key=keys[0];slot=order[0];
    }else{
      key=max(max(max(keys[0],keys[1]),max(keys[2],keys[3])),
              max(max(keys[4],keys[5]),max(keys[6],keys[7])));
      int mask=0;
      #pragma unroll
      for(int j=0;j<8;++j)mask |= (keys[j]==key ? 1<<j:0);
      slot=__ffs(mask)-1;
    }
    unsigned best=key;
    int winner,pos;
    if constexpr(Mode==2){
      int idx=lane*8+slot;
      #pragma unroll
      for(int d=16;d;d/=2){
        unsigned other=__shfl_xor_sync(FULL,best,d);
        int alt=__shfl_xor_sync(FULL,idx,d);
        idx=(other>best||(other==best&&alt<idx))?alt:idx;
        best=max(other,best);
      }
      winner=idx>>3;pos=idx&7;
    }else{
      #pragma unroll
      for(int d=16;d;d/=2)best=max(best,__shfl_xor_sync(FULL,best,d));
      winner=__ffs(__ballot_sync(FULL,key==best))-1;
      pos=__shfl_sync(FULL,slot,winner);
    }
    float z=__uint_as_float(best-1);
    selected+=z;
    if(lane==k){picked=winner*8+pos;chosen=z;}
    if constexpr(Mode==3){
      #pragma unroll
      for(int j=0;j<7;++j)if(lane==winner){keys[j]=keys[j+1];order[j]=order[j+1];}
      if(lane==winner)keys[7]=0;
    }else{
      #pragma unroll
      for(int j=0;j<8;++j)if(lane==winner&&slot==j)keys[j]=0;
    }
  }
  if constexpr(Fuse)__syncthreads();
'''+a[j:]
a=a.replace('    expert[row*8+lane]=pad&&pad[row]?-1:int(picked);',r'''    const int id=pad&&pad[row]?-1:int(picked);
    expert[row*8+lane]=id;
    if constexpr(Fuse){
      const int j=row*8+lane;
      sm_id[j]=(unsigned)id;
      if(original)original[j]=id;
      if((unsigned)id<256)atomicOr(&used[j>>5][id],1u<<(j&31));
    }''')
b=Path('route_masks.cuh').read_text()
a=a.rstrip()[:-1]+r'''  if constexpr(Fuse){
    __syncthreads();
    unsigned e=(t<64)?sm_id[t]:256;
'''+b[b.index('  const unsigned lo=used'):b.index('extern "C"')]+r'''}
extern "C" int select12_call(const half*x,float*p,int*id,int*src,int renorm,const bool*pad,
      const int* fmt,int* logical,int* original,Task* tasks,int* n,int* stats,int fallback,int v,cudaStream_t stream){
#define PICK(N,W,M,F,U) case N:select12<W,M,F,U><<<8/W,32*W,0,stream>>>(x,p,id,src,renorm,pad,fmt,logical,original,tasks,n,stats,fallback);break
  if(v>=800 && ((unsigned)fallback>=256||!fmt||!logical||!tasks||!n||!stats))return cudaErrorInvalidValue;
  switch(v){
'''
for w in (1,4,8):
    for mode in range(4):
        for u in (1,8):
            n=w*100+mode*10+u
            a+=f'    PICK({n},{w},{mode},{str(w==8).lower()},{u});\n'
a+=r'''    default:return -1;
  }
  return cudaPeekAtLastError();
}
extern "C" int top8(const half*x,float*p,int*id,int*src,int renorm,const bool*pad,int v,cudaStream_t stream){
  if(v>=800)return cudaErrorInvalidValue;
  return select12_call(x,p,id,src,renorm,pad,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,0,v,stream);
}
'''
Path('opt.cu').write_text(a)
print(hashlib.sha256(a.encode()).hexdigest())
