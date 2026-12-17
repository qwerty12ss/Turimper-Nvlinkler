__device__ __forceinline__ unsigned packed(float a,float b){
 return unsigned(__half_as_ushort(__float2half_rn(a)))|(unsigned(__half_as_ushort(__float2half_rn(b)))<<16);
}
__global__ void TensorMask(const float4 *planes,const float4 *meta,unsigned *out,int n){
 int tid=threadIdx.x, w=tid>>5, lane=tid&31, g=lane>>2, j=lane&3, first=16*blockIdx.x;
 __shared__ unsigned part[4][16];
 float4 a=meta[min(n-1,first+g)],b=meta[min(n-1,first+g+8)];
 unsigned u=j==0?packed(a.x,a.y):j==1?packed(a.z,1):0;
 unsigned v=j==0?packed(b.x,b.y):j==1?packed(b.z,1):0;
 bool lo=false,hi=false;
 #pragma unroll
 for(int r=0;r<4;r++){
   int c=w*32+8*r+g;
   float4 d=c<120?planes[c]:make_float4(0,0,5,0);
   unsigned f=j==0?packed(d.x,d.y):j==1?packed(1,-fminf(d.z,5)):0;
   float x=0,y=0,z=0,t=0;
   asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
    :"+f"(x),"+f"(y),"+f"(z),"+f"(t):"r"(u),"r"(v),"r"(f));
   lo|=fmaxf(x,y)>=-.003f;hi|=fmaxf(z,t)>=-.003f;
 }
 unsigned l=__ballot_sync(~0u,lo),h=__ballot_sync(~0u,hi);
 if(!j){part[w][g]=(l>>(g*4))&15;part[w][g+8]=(h>>(g*4))&15;}
 __syncthreads();
 if(tid<16&&first+tid<n)out[first+tid]=!!(part[0][tid]|part[1][tid]|part[2][tid]|part[3][tid]);
}
