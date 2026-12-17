from pathlib import Path
import hashlib
import gen_mem
here=Path(__file__).parent.resolve()
r=here.parents[2]/'qwen4-fp8-sm75-tp2'/'mixed75/kernels'
def once(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
m=(r/'mix13.cu').read_text()
w=(r/'w2.cu').read_text()
s=(here/'sum.cu').read_text()
init=m[:m.index('template<bool FP4, int S>')]
left=w[w.index('// A row'):w.index('// Keep the two original')]
sig=w[w.index('extern "C" int w2'):w.index(' #define DOWN')]
src=gen_mem.header+init+gen_mem.body(left,False)
src=once(src,'template<int WARP,int S,int Mode>','template<int WARP,int S,int Mode,bool Planar>')
src=once(src,'''     #pragma unroll
     for(int j=0;j<4;j++){
       int p=out+j*16;
       y[p]=__float2half_rn(c[j][z]*alpha);
       y[p+8]=__float2half_rn(c[j][2+z]*alpha);
     }''', '''     if constexpr(Planar){
       struct alignas(16) V8 {half f[8];};
       V8 vec;
       #pragma unroll
       for(int j=0;j<4;j++){
         vec.f[j*2]=__float2half_rn(c[j][z]*alpha);
         vec.f[j*2+1]=__float2half_rn(c[j][2+z]*alpha);
       }
       reinterpret_cast<V8*>(y)[dst*256+n64*8+lane/4]=vec;
     } else {
       #pragma unroll
       for(int j=0;j<4;j++){
         int p=out+j*16;
         y[p]=__float2half_rn(c[j][z]*alpha);
         y[p+8]=__float2half_rn(c[j][2+z]*alpha);
       }
     }''')
src+=sig.replace('int w2(','int w2layout(')+'''
 #define DO(w,p) mix2<w,1,p,true><<<(32/w)*64,32*w,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y)
 switch(which){
   case 1:DO(1,0);break; case 11:DO(1,5);break;
   case 2:DO(2,0);break; case 12:DO(2,5);break;
   case 4:DO(4,0);break; case 14:DO(4,5);break;
   default:return cudaErrorInvalidValue;
 }
 #undef DO
 return cudaPeekAtLastError();
}
'''
su=s[s.index("template<int N> struct alignas"):s.index('extern "C" int sum12_launch')]
su=once(su,'template<int Width, int Kind, int B>','template<int Width, int Kind, int B, int Restore>')
su=once(su,'void sum12(','void restore12(')
su=once(su,'  out[k]=ans;', '''  const int base=k*Width;
  if constexpr (Restore==0) {
     #pragma unroll
     for(int e=0;e<Width;e++){
       int f=(base&~63)+((base&7)+e)*8+((base>>3)&7);
       reinterpret_cast<half*>(out)[f]=ans.v[e];
     }
  }else if constexpr (Restore==1){
     __shared__ __align__(16) unsigned short buf[B*Width];
     #pragma unroll
     for(int e=0;e<Width;e++){
       int f=((threadIdx.x*Width)&~63)+((base&7)+e)*8+((base>>3)&7);
       buf[f]=__half_as_ushort(ans.v[e]);
     }
     __syncthreads();
     out[k]=reinterpret_cast<Lane<Width>*>(buf)[threadIdx.x];
  }else if constexpr (Restore==2){
     __shared__ __align__(16) unsigned short buf[B*Width];
     reinterpret_cast<Lane<Width>*>(buf)[threadIdx.x]=ans;
     __syncthreads();
     #pragma unroll
     for(int e=0;e<Width;e++){
       int f=((threadIdx.x*Width)&~63)+((base&7)+e)*8+((base>>3)&7);
       ans.v[e]=__ushort_as_half(buf[f]);
     }
     out[k]=ans;
  }''')
src+=su+r'''
extern "C" int sumlayout(const int *ids,const int *fmt,const int *logical,
                            const int *count,const float *prob,const half *y,
                            half *out,int which,cudaStream_t st) {
#define GO(K,W,B,R) case (R)*100000+(K)*10000+(W)*1000+B: \
     restore12<W,K,B,R><<<16384/W/B,B,0,st>>>(ids,fmt,logical,count,prob,\
                          (const Lane<W>*)y,(Lane<W>*)out);break;
#define TEST(K,R) GO(K,1,128,R) GO(K,2,64,R) GO(K,2,128,R) GO(K,4,32,R) GO(K,4,64,R)
#define GROUP(R) TEST(0,R) TEST(1,R) TEST(2,R)
 switch(which){GROUP(0) GROUP(1) GROUP(2) default:return cudaErrorInvalidValue;}
#undef TEST
#undef GO
#undef GROUP
 return cudaPeekAtLastError();
}
'''
(here/'out.cu').write_text(src)
for p in (r/'mix13.cu',r/'w2.cu',here/'sum.cu'): print(p.name,hashlib.sha256(p.read_bytes()).hexdigest())
