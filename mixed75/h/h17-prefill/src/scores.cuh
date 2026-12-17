// QSA SM75. Four heads of the same (query, key) in one thread.
__global__ void order_q(const half* q,float* work,int pitch,int rows,int offset){
  // Each pair of heads of a query occupies adjacent MMA columns.
  int lane=threadIdx.x%32,base=(blockIdx.x*4+threadIdx.x/32)*8;
  if(base>=rows)return;
  int row=(lane/8), h=(lane/4)%2, d=(lane%4)*2;
  #pragma unroll
  for(int s=0;s<16;s++) {
    auto at=[&](int r,int head){return *reinterpret_cast<const unsigned*>(
            q+(base+row+r)*512+(h+head)*128+8*s+d);};
    uint4 a=make_uint4(at(0,0),at(0,2),at(4,0),at(4,2));
    *reinterpret_cast<uint4*>(work+(base+s/2)*pitch+offset+128*(s%2)+4*lane)=a;
  }
}
__device__ __forceinline__ void step4(float *a,unsigned k0,unsigned k1,unsigned q){
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
    :"+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]):"r"(k0),"r"(k1),"r"(q));
}
template<int M,bool FILTER,bool SAMPLE=false>
__global__ void scores(const half *k,const int *table,const int *vis,
                       float *work,int rows,int width,int kb,int pg,Meta *stats,float *output){
  constexpr int W=M/4;
  int t=threadIdx.x, w=t/32,l=t%32;
  int x=(SAMPLE?blockIdx.x:blockIdx.y)*64,y=(SAMPLE?blockIdx.y:blockIdx.x)*M;
  if constexpr(SAMPLE){
    int tiles=min(vis[y],width)/64;
    if(tiles<64)return;
    x=((2*(int)blockIdx.x+1)*tiles/128)*64;
  } else if(x>=vis[min(y+M,rows)-1])return;
  __shared__ __align__(32) half key[64][136];
  static_assert(W*8*40*sizeof(float)<=sizeof(key));
  auto tmp=reinterpret_cast<float (*)[8][40]>(key);
  const half* src=k+(int64_t)table[x/pg]*kb+(x%pg)*128;
  #pragma unroll
  for(int a=t;a<1024;a+=W*32)
    *reinterpret_cast<uint4*>(&key[a/16][a%16*8])=reinterpret_cast<const uint4*>(src)[a];
  int base=y+(w/2)*8, col=(w%2)*32;
  float acc[4][8]={};
  __syncthreads();
  // Keep the entire CTA live through the last read of the shared K tile.
  if(base<rows) {
    #pragma unroll
    for(int s=0;s<16;s++) {
      uint4 q=*reinterpret_cast<const uint4*>(work+(base+s/2)*((FILTER||SAMPLE)?width:256)+((FILTER||SAMPLE)?4096:0)+128*(s%2)+4*l);
      unsigned a=__cvta_generic_to_shared(&key[col+l][s*8]);
      unsigned k0,k1,k2,k3;
      asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3},[%4];":
                   "=r"(k0),"=r"(k1),"=r"(k2),"=r"(k3):"r"(a));
      #pragma unroll
      for(int j=0;j<4;j++) {
        unsigned f=j==0?q.x:(j==1?q.y:(j==2?q.z:q.w));
        step4(acc[j],k0,k1,f);
        step4(acc[j]+4,k2,k3,f);
      }
    }
  }
  __syncthreads();
  if(base>=rows)return;
  // Row pitch 40 permutes the four 8-lane groups onto distinct banks.
  #pragma unroll
  for(int j=0;j<2;j++){
    #pragma unroll
    for(int i=0;i<4;i++){
      float4 r=make_float4(acc[j*2][2*i+0],acc[j*2][2*i+1],acc[j*2+1][2*i+0],acc[j*2+1][2*i+1]);
      tmp[w][j*4+l%4][i*8+l/4]=sum_relu<2>(r);
    }
  }
  __syncwarp();
  int c=x+col+l;
  #pragma unroll
  for(int j=0;j<8;j++){
    int r=base+j;
    float z=tmp[w][j][l];
    bool valid=c<vis[r];
    if constexpr(SAMPLE){
      work[r*width+blockIdx.x*64+col+l]=z;
    }else if constexpr(!FILTER){
      if(valid)output[r*width+c]=z;
    }else{
      bool take=valid && z>=stats[r].threshold;
      unsigned mask=__ballot_sync(~0u,take);
      if(mask){
        unsigned at=0;
        if(!l)at=atomicAdd(&stats[r].count,__popc(mask));
        at=__shfl_sync(~0u,at,0);
        unsigned pos=at+__popc(mask&((1u<<l)-1u));
        if(take && pos<CAP)
          reinterpret_cast<uint64_t*>(work+r*width)[pos]=pack_score_block(nonneg_score_key(z),c);
      }
      if(__any_sync(~0u,valid && !isfinite(z)) && !l)atomicExch(&stats[r].bad,1u);
    }
  }
}
