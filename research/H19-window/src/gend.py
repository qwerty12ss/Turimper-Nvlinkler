from pathlib import Path
import os
d=Path(__file__).parent
s=(Path(os.environ['p'])/'tp2-H6-engine-1215/delta.cu').read_text()
s=s.replace('template<int R>','template<int R,bool VEC>').replace('float4 h[R], saved[6][R];','''float4 h[R], saved[6][R];
    float vt[T][R];
    #pragma unroll
    for(int i=0;i<T;i++){
        const float* p=terms+(i*H+head)*W+128+v;
        if constexpr(VEC){
            float2 f=*reinterpret_cast<const float2*>(p);
            vt[i][0]=f.x;vt[i][1]=f.y;
        }else{
            #pragma unroll
            for(int r=0;r<R;r++)vt[i][r]=p[r];
        }
    }
    __syncwarp();''').replace('const float value=entry[128+v+r];','const float value=vt[i][r];').replace('        __syncwarp();\n        if(lane==0){','        if(lane==0){')
s=s.replace('if(rows==1) verifyRows<1>', 'if(rows==1) verifyRows<1,false>').replace('else if(rows==2) verifyRows<2>', 'else if(rows==3) verifyRows<2,true><<<32768/threads,threads,0,st>>>(bank,tree,terms,out);\n    else if(rows==2) verifyRows<2,false>')
s=s.replace('__global__ void finishDelta','template<int L> __global__ void finishDelta')
s=s.replace('    #pragma unroll 1\n    for(int j=0;j<n;++j){','''    float4 keys[L];float d[L],a[L];
    #pragma unroll
    for(int j=0;j<L;j++){
        int node=j<n?path[j]:0;
        if((unsigned)node>=T)return;
        const float *x=terms+(node*H+h)*W;
        keys[j]=*(const float4*)(x-(h&1)*W+k);
        a[j]=x[256];d[j]=x[128+v];
    }
    #pragma unroll
    for(int j=0;j<L;j++)if(j<n)b=update(mul(b,a[j]),keys[j],d[j]);
    #pragma unroll 1
    for(int j=L;j<n;++j){''')
s=s.replace('finish_delta(const State* states,int rows','finish_delta(int l,const State* states,int rows').replace('    finishDelta<<<dim3(256,rows),256,0,st>>>(states,path,count);','''    switch(l){
    #define CASE(i,t) case (i*1000+t):finishDelta<i><<<dim3(65536/t,rows),t,0,st>>>(states,path,count);break
    CASE(1,256);CASE(2,256);CASE(3,256);CASE(4,256);CASE(2,128);CASE(4,128);CASE(8,128);
    default:return -1;
    }''')
(d/'gdn.cu').write_text(s)
