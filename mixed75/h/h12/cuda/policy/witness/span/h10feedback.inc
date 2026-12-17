// Local alternative from the existing 61 tile winners for the last visited
// target row. This is vocabulary selection only, not a verifier probability.
__device__ __forceinline__ bool legal10(int t,int base){
    return t>=(base?23296:0) && t<(base?124160:98304);
}
__global__ void renew10(const int* tokens,const int* count,int base,
    const uint4* __restrict__ wide,uint4* __restrict__ compact,int* map,
    const int* slots,unsigned char* active,int* cursor,
    const float2 *tiles,const int *path){
    __shared__ int src[17],dst[17],num;
    int ix=threadIdx.x;
    bool use=ctl.mode>=2;
    int total=*count;
    int win=tokens[total-1]-base;
    if(ix==0){
        int n=0,c=*cursor;
        // These counters refer to original membership, before any token of
        // this verified path has been inserted into the draft head.
        if(ctl.diag && total<=7 && win>=0 && win<124160){
            if(!legal10(win,base))counters[40]++;
            else if(active[win])counters[41]++;
            else counters[42]++;
        }
        for(int i=0;i<total && i<8;i++){
            int t=tokens[i]-base;
            if(!legal10(t,base))continue;
            int spec=fb.speculative[t]; // slot+1 for candidate, zero otherwise
            if(active[t] && (!spec || !use))continue;
            if(!use && spec){
                counters[45]++;
                fb.speculative[t]=0;
            }
            int k=slots[use?c%(512-AUX):c&511];
            c++;
            int old=map[k];
            if(use && spec){
                // Confirmed guessed ID. Exchange with the next protected slot.
                // The old protected ID remains available until this guessed slot turns over.
                int w=slots[(512-AUX)+spec-1];
                map[w]=old; src[n]=old;dst[n++]=w;
                fb.speculative[t]=0;
                counters[45]++;
            }else{
                active[old]=0;
                active[t]=1;
            }
            map[k]=t;
            src[n]=t;dst[n++]=k;
        }
        *cursor=c;
        num=n;
        if(!tiles)counters[46]++;
    }
    __syncthreads();
    // Only the TP owner of the actual winner may suggest a nearby token.
    // A tile containing two close IDs loses its runner-up. Do not call this exact top-2.
    if(ix<32 && tiles && win>=0 && win<124160){
        const float2 *row=tiles+int(path[total-1])*61;
        float2 winner=row[win/2048];
        float best=-CUDART_INF_F;
        int id=124160;
        for(int k=ix;k<61;k+=32){
            float2 v=row[k];
            int t=int(v.y);
            if(t!=win && legal10(t,base) && !active[t] && !fb.speculative[t]
               && (v.x>best || (v.x==best && t<id))){id=t;best=v.x;}
        }
        for(int d=16;d;d/=2){
            float alt=__shfl_xor_sync(0xffffffff,best,d);
            int other=__shfl_xor_sync(0xffffffff,id,d);
            if(alt>best || (alt==best && other<id)){id=other;best=alt;}
        }
        if(!ix){
            counters[47]++;
            if((int)winner.y!=win)counters[48]++;
            else if(id<124160 && isfinite(best) && isfinite(winner.x) &&
                    best<=winner.x && winner.x-best<=4.f){
                int which=fb.cursor++ & (AUX-1);
                int ev=fb.latest[which]-1;
                // Confirmed forecasts may already have moved to protected rows.
                if(ev>=0 && fb.speculative[ev]==which+1)fb.speculative[ev]=0;
                fb.latest[which]=id+1;
                fb.speculative[id]=which+1;
                counters[44]++;
                if(use){
                    int w=slots[512-AUX+which];
                    active[map[w]]=0;
                    map[w]=id;
                    active[id]=1;
                    src[num]=id;
                    dst[num]=w;
                    num++;
                }
            }
        }
    }
    __syncthreads();
    // Each lane owns its column, including the case of two writes to one slot.
    for(int j=0;j<num;j++)
        compact[dst[j]*256+ix]=wide[src[j]*256+ix];
}
extern "C" int online10(const int *tokens,const int *count,int base,const uint4 *weights,
    uint4 *compact,int *map,const int *slots,unsigned char *active,int *cursor,
    const float2 *tiles,const int *path,cudaStream_t st) {
    renew10<<<1,256,0,st>>>(tokens,count,base,weights,compact,map,slots,active,cursor,tiles,path);
    return cudaPeekAtLastError();
}
