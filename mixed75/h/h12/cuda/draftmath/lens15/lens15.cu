// K7 query-key prologue. Only prepare the Q operands in FP32. Expanding
// both operands cuts occupancy below the measured four CTAs/SM in v22.
#define att12 frozen22
#include "../tuned/datt12.cu"
#undef att12

D long long phys15(const Args &a,int z){
    // Entry guarded by page == 2304 and token stride == 256 on both K and V.
    int page=z/2304;
    return (long long)a.pages[page]*a.pitch+(z-page*2304)*256;
}
D uint4 bits15(float4 x){
    return make_uint4(__float_as_uint(x.x),__float_as_uint(x.y),
                      __float_as_uint(x.z),__float_as_uint(x.w));
}

template<int K,int NR,bool PREPARE,bool CONST>
__global__ void dot15(Args a){
    int g=blockIdx.y,tile=blockIdx.x*K;
    Range r; int qsize;
    if(!r.full(a,g,qsize)||r.start+tile>=r.stop)return;
    const int th=threadIdx.x;
    const int row0=th>>4,lane=th&15;
    constexpr int N=256/NR;
    constexpr int L=PREPARE?2:1;
    __shared__ uint4 qs[16*L][16];
    __shared__ uint4 ks[K][16][16];
    // Load K first, leaving independent Q loads and conversions visible
    // to the scheduler before the shared-memory reads.
    #pragma unroll
    for(int k=0;k<K;k++){
       int pos=(r.start+tile+k)*16;
       const H* src=pos<r.end?a.k+phys15(a,pos):nullptr;
       #pragma unroll
       for(int i=0;i<NR;i++){
          int row=row0+i*N/16;
          ks[k][lane][row^lane]=src?g4(src+row*(CONST?256:a.step)+lane*8):z4();
       }
    }
    #pragma unroll
    for(int i=0;i<NR;i++){
       int row=row0+i*N/16, absrow=g*16+row;
       uint4 q=(absrow>>3)<qsize ? g4(rowq(a,absrow)+lane*8):z4();
       if(PREPARE){
           qs[2*lane][row^lane]=bits15(f4lo(q));
           qs[2*lane+1][row^lane]=bits15(f4hi(q));
       }else qs[lane][row^lane]=q;
    }
    __syncthreads();
    float logits[NR][K]={};
    #pragma unroll
    for(int h=0;h<16;h++){
        uint4 v[K];
        #pragma unroll
        for(int k=0;k<K;k++)v[k]=ks[k][h][lane^h];
        #pragma unroll
        for(int d=0;d<L;d++){
            uint4 u[NR];
            #pragma unroll
            for(int i=0;i<NR;i++)u[i]=qs[h*L+d][(row0+i*N/16)^h];
            #pragma unroll
            for(int j=0;j<8/L;j++){
                #pragma unroll
                for(int i=0;i<NR;i++){
                    uint4 p=u[i];
                    float q=PREPARE?__uint_as_float(j==0?p.x:j==1?p.y:j==2?p.z:p.w):get4(p,j);
                    #pragma unroll
                    for(int k=0;k<K;k++)logits[i][k]=__fmaf_rn(q,get4(v[k],4*d+j),logits[i][k]);
                }
            }
        }
    }
    #pragma unroll
    for(int k=0;k<K;k++){
        if(r.start+tile+k>=r.stop)continue;
        #pragma unroll
        for(int i=0;i<NR;i++){
           int row=row0+i*N/16;
           a.scratch[((g*TILES+tile+k)*16+row)*16+lane]=
                score(a,logits[i][k],r.lo+(row>>3),(r.start+tile+k)*16+lane);
        }
    }
}

// Each warp covers two logits rows. Split=2 gives two independent
// half-width memory streams with identical softmax and disjoint outputs.
template<int SPLIT,bool CHECK,bool CONST>
D void pv_part15(Args a,const Range &r,int row0,int lane,int seg){
    constexpr int DIMS=4/SPLIT;
    const int group=row0/16,row=row0+(lane>>4);
    int basecol=lane*DIMS+(SPLIT==1?0:blockIdx.z*64);
    float mx=-CUDART_INF_F,sum=1.f;
    float val[2][DIMS]={};
    #pragma unroll 1
    for(int t=r.first;t<r.stop;t++){
        int z=t*16;
        const H *v=a.v+phys15(a,z)+basecol;
        float s=a.scratch[((group*TILES+t-r.start)*16+(row&15))*16+(lane&15)];
        uint2 tile[16];
        #pragma unroll
        for(int j=0;j<16;j++){
            const H* src=v+j*(CONST?256:a.step);
            if constexpr(SPLIT==1)tile[j]=*reinterpret_cast<const uint2*>(src);
            else tile[j]=make_uint2(*reinterpret_cast<const unsigned*>(src),0);
        }
        float prev=mx;
        mx=fmaxf(mx,get_max(s));
        float safe=mx>-CUDART_INF_F?mx:0.f;
        float p=exp_native(__fsub_rn(s,safe));
        float alpha=exp_native(__fsub_rn(prev,safe));
        sum=__fmaf_rn(sum,alpha,get_sum(p));
        p=__half2float(__float2half_rn(p));
        #pragma unroll
        for(int k=0;k<2;k++){
            float rescale=__shfl_sync(FULL,alpha,16*k);
            #pragma unroll
            for(int i=0;i<DIMS;i++)val[k][i]=__fmul_rn(val[k][i],rescale);
        }
        #pragma unroll
        for(int j=0;j<16;j++){
            int key=z+j;
            uint2 p2=CHECK && !(key<r.end && key>r.lo-2048) ? make_uint2(0,0):tile[j];
            float4 values=make_float4(hx(p2.x,0),hx(p2.x,1),hx(p2.y,0),hx(p2.y,1));
            #pragma unroll
            for(int k=0;k<2;k++){
                float w=__shfl_sync(FULL,p,16*k+j);
                #pragma unroll
                for(int i=0;i<DIMS;i++)val[k][i]=__fmaf_rn(getf(values,i),w,val[k][i]);
            }
        }
    }
    if(!(lane&15) && !blockIdx.z){a.mx[row*16+seg]=mx;a.sum[row*16+seg]=sum;}
    #pragma unroll
    for(int k=0;k<2;k++){
        float* y=a.out+((row0+k)*16+seg)*128+basecol;
        if constexpr(SPLIT==1)*reinterpret_cast<float4*>(y)=make_float4(val[k][0],val[k][1],val[k][2],val[k][3]);
        else *reinterpret_cast<float2*>(y)=make_float2(val[k][0],val[k][1]);
    }
}
template<int R,int SPLIT,bool FAST,bool CONST>
__global__ void pv15(Args a){
    int row0=blockIdx.y*R+(threadIdx.x>>5)*2;
    int lane=threadIdx.x&31,seg=blockIdx.x;
    Range r; int qsize;
    if(!r.segment(a,row0/16,seg,qsize) || row0/8>=qsize)return;
    if(FAST && r.first*16>r.lo-2048 && r.stop*16<=r.end)
        pv_part15<SPLIT,false,CONST>(a,r,row0,lane,seg);
    else pv_part15<SPLIT,true,CONST>(a,r,row0,lane,seg);
}

// The original Triton PTX uses a full (not RN) FP32 divide.
D float ratio15(float x,float den){
    float out;
    asm("div.full.f32 %0,%1,%2;" : "=f"(out) : "f"(x),"f"(den));
    return den==0.f?0.f:out;
}

// Preserve the first XOR butterfly as FMA(local_scale,local_sum,rounded_peer_product).
// Lanes 0..7 and 8..15 can therefore yield different denominators. Do NOT
// broadcast the denominator from lane zero across the entire head.
template<int W,bool PREFETCH>
__global__ void finish15(H *out,const float* vals,const float* peaks,const float* sums,
                         const int* lens,const int* starts,int s0,int s1){
    static_assert(W==1||W==2||W==4);
    int row=blockIdx.x, n=*lens;
    if((row>>3)>=starts[1]||n<=0)return;
    int warp=threadIdx.x>>5,lane=threadIdx.x&31;
    constexpr int STRIP=4/W;
    __shared__ float4 stash[(W>1?W-1:1)][32];
    int i=row*16+(lane&15);
    int num=16;
    if(n<=2048){
        int width=16*((n+255)/256);
        num=(n+width-1)/width;
    }
    bool present=(lane&15)<num;
    float m=present?peaks[i]:-CUDART_INF_F,sum=present?sums[i]:0.f;
    float4 values[STRIP][4];
    auto fetch=[&](){
        #pragma unroll
        for(int p=0;p<STRIP;p++){
            #pragma unroll
            for(int j=0;j<4;j++){
                int seg=warp+p*W+4*j;
                values[p][j]=seg<num?*reinterpret_cast<const float4*>(vals+(row*16+seg)*128+4*lane):make_float4(0.f,0.f,0.f,0.f);
            }
        }
    };
    if(PREFETCH)fetch();
    bool valid=present && sum>0.f && m!=-CUDART_INF_F;
    sum=present?sum:0.f;
    m=valid?m:-CUDART_INF_F;
    unsigned valid_mask=__ballot_sync(FULL,valid);
    float maximum=get_max(m);
    float weight=valid?exp_native(__fsub_rn(m,maximum)):0.f;
    float t=__fmul_rn(weight,sum);
    float den=__fmaf_rn(weight,sum,__shfl_xor_sync(FULL,t,8));
    #pragma unroll
    for(int step=4;step;step/=2)den=__fadd_rn(den,__shfl_xor_sync(FULL,den,step));
    if(!PREFETCH)fetch();
    float partial[STRIP][4];
    #pragma unroll
    for(int p=0;p<STRIP;p++){
        float4 x[4];
        float w[4];
        #pragma unroll
        for(int j=0;j<4;j++){
            int seg=warp+p*W+4*j;
            x[j]=(valid_mask&(1u<<seg))?values[p][j]:make_float4(0.f,0.f,0.f,0.f);
            w[j]=__shfl_sync(FULL,weight,seg);
        }
        #pragma unroll
        for(int k=0;k<4;k++){
            // Keep the contraction pattern of the compiled 16x128 reduction.
            int a=(k==1||k==2)?1:0,b=1-a;
            float left=__fmaf_rn(getf(x[a],k),w[a],__fmul_rn(getf(x[b],k),w[b]));
            float right=__fmaf_rn(getf(x[2],k),w[2],__fmul_rn(getf(x[3],k),w[3]));
            partial[p][k]=__fadd_rn(left,right);
        }
    }
    float result[4];
    #pragma unroll
    for(int k=0;k<4;k++){
        if constexpr(W==1){
            float even=__fadd_rn(partial[0][k],partial[2][k]);
            float odd=__fadd_rn(partial[1][k],partial[3][k]);
            result[k]=__fadd_rn(even,odd);
        }else if constexpr(W==2)result[k]=__fadd_rn(partial[0][k],partial[1][k]);
        else result[k]=partial[0][k];
    }
    if constexpr(W>1){
        if(warp)stash[warp-1][lane]=make_float4(result[0],result[1],result[2],result[3]);
        __syncthreads();
        if(warp)return;
        float4 odd=stash[0][lane];
        if constexpr(W==4){
            float4 even2=stash[1][lane],odd2=stash[2][lane];
            #pragma unroll
            for(int k=0;k<4;k++){
                float even=__fadd_rn(result[k],getf(even2,k));
                float both=__fadd_rn(getf(odd,k),getf(odd2,k));
                result[k]=__fadd_rn(even,both);
            }
        }else{
            #pragma unroll
            for(int k=0;k<4;k++)result[k]=__fadd_rn(result[k],getf(odd,k));
        }
    }
    uint2 packed;
    #pragma unroll
    for(int k=0;k<2;k++){
        unsigned lo=__half_as_ushort(__float2half_rn(ratio15(result[2*k],den)));
        unsigned hi=__half_as_ushort(__float2half_rn(ratio15(result[2*k+1],den)));
        if(k)packed.y=lo|(hi<<16);else packed.x=lo|(hi<<16);
    }
    *reinterpret_cast<uint2*>(out+(row>>3)*s0+(row&7)*s1+lane*4)=packed;
}

extern "C" int lens_pair(int qv,int pv,const H* q,const H *k,const H *v,
         const int *pages,const int *lens,const int *starts,
         float *out,float *mx,float *sum,float *scratch,
         int page,int pitch,int step,int qpitch,int qhead,float scale,cudaStream_t stream){
    const Args a={q,k,v,pages,lens,starts,out,mx,sum,scratch,page,pitch,step,qpitch,qhead,scale};
    if(page!=2304||step!=256||pitch%8||qpitch%8||qhead%8)return -4;
#define Q15(K,NR,PRE) dot15<K,NR,PRE,true><<<dim3((TILES+K-1)/K,4),256/NR,0,stream>>>(a)
    switch(qv){
        case -1:break;
        case 0:XORQ;break;
        case 1:Q15(2,2,false);break;
        case 2:Q15(2,2,true);break;
        case 3:Q15(3,2,true);break;
        case 4:Q15(4,2,true);break;
        case 5:Q15(3,2,false);break;
        case 6:Q15(4,2,false);break;
        case 7:Q15(2,4,true);break;
        case 8:Q15(2,1,true);break;
        case 9:Q15(1,2,true);break;
        case 10:Q15(2,4,false);break;
        case 11:Q15(3,1,true);break;
        case 12:Q15(4,1,true);break;
        default:return -1;
    }
#define P15(R,S,F) pv15<R,S,F,true><<<dim3(16,64/R,S),16*R,0,stream>>>(a)
    switch(pv){
        case -1:break;
        case 0:PAIR(8,16);break;
        case 1:P15(8,1,true);break;
        case 2:P15(8,1,false);break;
        case 3:P15(4,1,true);break;
        case 4:P15(16,1,true);break;
        case 5:P15(8,2,true);break;
        case 6:P15(8,2,false);break;
        case 7:P15(4,2,true);break;
        case 8:P15(16,2,true);break;
        default:return -2;
    }
    return (int)cudaPeekAtLastError();
}
extern "C" int lens_end(int mode,H* y,const float* vals,const float* peaks,const float* sums,
                           const int* lens,const int* starts,int s0,int s1,cudaStream_t stream){
    if(s0%4||s1%4)return -4;
#define F15(W,P) finish15<W,P><<<64,32*W,0,stream>>>(y,vals,peaks,sums,lens,starts,s0,s1)
    switch(mode){
        case 1:F15(4,true);break;
        case 2:F15(4,false);break;
        case 3:F15(2,true);break;
        case 4:F15(2,false);break;
        case 5:F15(1,true);break;
        case 6:F15(1,false);break;
        default:return -3;
    }
    return (int)cudaPeekAtLastError();
}
